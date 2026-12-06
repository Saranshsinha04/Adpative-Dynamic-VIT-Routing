"""
In-memory session store and anti-abuse guard.
Enforces:
  - Hard reprocessing cap of MAX_REPROCESS_ATTEMPTS = 5 per uploaded image session
  - TTL (30 minutes) and max session count (200, LRU/oldest eviction)
  - Per-IP sliding-window rate limit (60 predict/reprocess requests per 10 minutes)
"""

from collections import deque
import threading
import time
import uuid
from typing import Deque, Dict, Optional, Tuple

MAX_REPROCESS_ATTEMPTS = 5
SESSION_TTL_SECONDS = 30 * 60
MAX_SESSIONS = 200
IP_RATE_LIMIT_MAX = 60
IP_RATE_LIMIT_WINDOW_SECONDS = 10 * 60


class SessionGuard:
    def __init__(
        self,
        max_attempts: int = MAX_REPROCESS_ATTEMPTS,
        ttl_seconds: int = SESSION_TTL_SECONDS,
        max_sessions: int = MAX_SESSIONS,
        ip_limit: int = IP_RATE_LIMIT_MAX,
        ip_window_seconds: int = IP_RATE_LIMIT_WINDOW_SECONDS,
    ):
        self.max_attempts = max_attempts
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self.ip_limit = ip_limit
        self.ip_window_seconds = ip_window_seconds
        self._lock = threading.Lock()
        self._sessions: Dict[str, Dict] = {}
        self._ip_hits: Dict[str, Deque[float]] = {}

    def _evict_expired_locked(self, now: float) -> None:
        expired = [
            sid for sid, data in self._sessions.items()
            if (now - data["last"]) > self.ttl_seconds
        ]
        for sid in expired:
            del self._sessions[sid]

        while len(self._sessions) > self.max_sessions:
            oldest_sid = min(self._sessions.items(), key=lambda item: item[1]["last"])[0]
            del self._sessions[oldest_sid]

    def check_ip_rate_limit(self, client_ip: str) -> Tuple[bool, int]:
        """Returns (allowed, retry_after_seconds)."""
        now = time.time()
        ip_key = client_ip or "unknown"
        with self._lock:
            dq = self._ip_hits.setdefault(ip_key, deque())
            cutoff = now - self.ip_window_seconds
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= self.ip_limit:
                retry_after = max(1, int(self.ip_window_seconds - (now - dq[0])))
                return False, retry_after
            dq.append(now)
            return True, 0

    def create_session(self, image_bytes: bytes, domain: str) -> str:
        now = time.time()
        session_id = uuid.uuid4().hex
        with self._lock:
            self._evict_expired_locked(now)
            self._sessions[session_id] = {
                "image_bytes": image_bytes,
                "domain": domain,
                "attempts": 0,
                "cumulative_mflops": {
                    "standard": 0.0,
                    "dynamic": 0.0,
                    "skdr": 0.0,
                },
                "created": now,
                "last": now,
            }
            self._evict_expired_locked(now)
        return session_id

    def get_session(self, session_id: str) -> Optional[Dict]:
        now = time.time()
        with self._lock:
            self._evict_expired_locked(now)
            sess = self._sessions.get(session_id)
            if sess is None:
                return None
            sess["last"] = now
            return {
                "image_bytes": sess["image_bytes"],
                "domain": sess["domain"],
                "attempts": sess["attempts"],
                "cumulative_mflops": dict(sess["cumulative_mflops"]),
            }

    def try_increment(self, session_id: str) -> Tuple[str, Optional[Dict]]:
        """
        Atomically check and increment reprocess attempt counter.
        Returns:
          ("not_found", None) if missing/expired
          ("capped", {"attempts_used": ..., "max_attempts": ...}) if attempts >= max_attempts
          ("ok", {"image_bytes": ..., "domain": ..., "attempt": ..., "attempts_remaining": ...})
        """
        now = time.time()
        with self._lock:
            self._evict_expired_locked(now)
            sess = self._sessions.get(session_id)
            if sess is None:
                return "not_found", None
            sess["last"] = now
            if sess["attempts"] >= self.max_attempts:
                return "capped", {
                    "detail": f"Maximum reprocessing cap ({self.max_attempts}/{self.max_attempts}) reached",
                    "capped": True,
                    "attempts_used": sess["attempts"],
                    "max_attempts": self.max_attempts,
                }
            sess["attempts"] += 1
            return "ok", {
                "image_bytes": sess["image_bytes"],
                "domain": sess["domain"],
                "attempt": sess["attempts"],
                "attempts_remaining": self.max_attempts - sess["attempts"],
                "max_attempts": self.max_attempts,
            }

    def record_mflops(self, session_id: str, results: Dict[str, Dict]) -> Dict[str, float]:
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                return {}
            for model_key, payload in results.items():
                if model_key in sess["cumulative_mflops"] and isinstance(payload, dict):
                    metrics = payload.get("metrics", {})
                    val = float(metrics.get("executed_mflops", 0.0))
                    sess["cumulative_mflops"][model_key] = round(
                        sess["cumulative_mflops"][model_key] + val, 2
                    )
            return dict(sess["cumulative_mflops"])

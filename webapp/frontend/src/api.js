const API_BASE = '/api'

async function handleResponse(res) {
  const data = await res.json().catch(() => ({}))
  if (!res.ok) {
    const err = new Error(data.detail || `Request failed (${res.status})`)
    err.status = res.status
    err.data = data
    throw err
  }
  return data
}

export async function fetchHealth() {
  const res = await fetch(`${API_BASE}/health`)
  return handleResponse(res)
}

export async function fetchDomains() {
  const res = await fetch(`${API_BASE}/domains`)
  return handleResponse(res)
}

export async function fetchResearchMetrics() {
  const res = await fetch(`${API_BASE}/research-metrics`)
  return handleResponse(res)
}

export async function fetchSamples(domain) {
  const res = await fetch(`${API_BASE}/samples/${encodeURIComponent(domain)}`)
  return handleResponse(res)
}

export async function predictImage({ file, domain, preset }) {
  const formData = new FormData()
  formData.append('file', file)
  formData.append('domain', domain)
  if (preset) {
    formData.append('preset', preset)
  }
  const res = await fetch(`${API_BASE}/predict`, {
    method: 'POST',
    body: formData,
  })
  return handleResponse(res)
}

export async function reprocessImage({ sessionId, domain, preset, models }) {
  const payload = {
    session_id: sessionId,
    domain,
    preset,
  }
  if (models && models.length > 0) {
    payload.models = models
  }
  const res = await fetch(`${API_BASE}/reprocess`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  return handleResponse(res)
}

import {
  Check,
  RotateCcw,
  Zap,
  Layers,
  Clock,
  ShieldAlert,
  ShieldCheck,
  Activity,
  Sparkles,
  Gauge,
} from 'lucide-react'
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  ReferenceLine,
  CartesianGrid,
} from 'recharts'

const CARD_THEMES = {
  standard: {
    title: 'Standard',
    subtitle: 'Fixed 12-Block Vision Transformer',
    badge: 'Baseline',
    border: 'border-slate-700/80',
    headerBg: 'from-slate-800/80 to-slate-900/60',
    accentText: 'text-slate-200',
    badgeStyle: 'bg-slate-800 text-slate-300 border-slate-700',
    barFill: 'bg-slate-400',
    blockActive: 'bg-slate-400',
    kpiAccent: 'text-slate-200',
  },
  dynamic: {
    title: 'Dynamic',
    subtitle: 'Sequential Confidence Early-Exit ViT',
    badge: 'Early-Exit Baseline',
    border: 'border-cyan-500/35',
    headerBg: 'from-cyan-950/50 to-slate-900/60',
    accentText: 'text-cyan-300',
    badgeStyle: 'bg-cyan-500/15 text-cyan-300 border-cyan-500/30',
    barFill: 'bg-cyan-400',
    blockActive: 'bg-cyan-400',
    kpiAccent: 'text-cyan-300',
  },
  skdr: {
    title: 'SKDR-ViT (Our Model)',
    subtitle: 'Speculative Kinematic Depth Routing',
    badge: 'Our Architecture',
    border: 'border-emerald-500/45 shadow-lg shadow-emerald-500/10',
    headerBg: 'from-emerald-950/60 via-teal-950/40 to-slate-900/60',
    accentText: 'text-emerald-300',
    badgeStyle: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/35',
    barFill: 'bg-emerald-400',
    blockActive: 'bg-emerald-400',
    kpiAccent: 'text-emerald-300',
  },
}

function formatLabel(raw) {
  if (!raw) return '—'
  return raw
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (ch) => ch.toUpperCase())
}

export default function ResultCard({
  modelKey,
  result,
  isMedical,
  confirmed,
  reprocessingThis,
  anyReprocessing,
  attemptsUsed,
  maxAttempts,
  capped,
  cumulativeMflops,
  onConfirmYes,
  onReprocessNo,
}) {
  const theme = CARD_THEMES[modelKey]
  const m = result?.metrics

  if (!result) return null

  const totalBlocks = m.total_blocks || 12
  const blocksUsed = m.blocks_executed || 12

  return (
    <div
      data-testid={`result-card-${modelKey}`}
      className={`glass-panel rounded-2xl border ${theme.border} flex flex-col overflow-hidden transition-all`}
    >
      {/* Card Header */}
      <div className={`bg-gradient-to-br ${theme.headerBg} px-5 py-4 border-b border-slate-800/80`}>
        <div className="flex items-start justify-between gap-2">
          <div>
            <h3 className={`text-lg font-bold tracking-tight ${theme.accentText} flex items-center gap-2`}>
              {modelKey === 'skdr' && <Sparkles className="h-4 w-4 text-emerald-400" />}
              {theme.title}
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">{theme.subtitle}</p>
          </div>
          <span className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${theme.badgeStyle}`}>
            {theme.badge}
          </span>
        </div>
      </div>

      {/* Prediction Body (Always Visible) */}
      <div className="p-5 flex-1 flex flex-col gap-4">
        <div>
          <div className="flex items-center justify-between gap-2 mb-1.5">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Final Prediction
            </span>
            {isMedical && result.is_malignant !== null && (
              <span
                className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-semibold border ${
                  result.is_malignant
                    ? 'bg-rose-500/15 text-rose-300 border-rose-500/35'
                    : 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30'
                }`}
              >
                {result.is_malignant ? (
                  <>
                    <ShieldAlert className="h-3 w-3" /> Malignant
                  </>
                ) : (
                  <>
                    <ShieldCheck className="h-3 w-3" /> Benign
                  </>
                )}
              </span>
            )}
          </div>

          <div className="rounded-xl bg-slate-900/90 border border-slate-800 p-3.5">
            <div className="text-lg font-bold text-white leading-snug break-words">
              {formatLabel(result.prediction)}
            </div>
            <div className="mt-2 flex items-center justify-between text-xs text-slate-400">
              <span>Top-1 Confidence</span>
              <span className="font-mono font-semibold text-slate-100">
                {(result.confidence * 100).toFixed(1)}%
              </span>
            </div>
            <div className="mt-1.5 h-2 w-full rounded-full bg-slate-800 overflow-hidden">
              <div
                className={`h-full rounded-full ${theme.barFill} transition-all duration-500`}
                style={{ width: `${Math.min(100, Math.max(2, result.confidence * 100))}%` }}
              />
            </div>
          </div>
        </div>

        {/* Top-3 Class Probabilities */}
        {Array.isArray(result.top_k) && result.top_k.length > 0 && (
          <div className="space-y-1.5">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Top-3 Class Probabilities
            </div>
            {result.top_k.map((item, idx) => (
              <div key={item.class_id ?? idx} className="space-y-0.5">
                <div className="flex justify-between text-xs">
                  <span className="text-slate-300 truncate pr-2">{formatLabel(item.label)}</span>
                  <span className="font-mono text-slate-400">{(item.prob * 100).toFixed(1)}%</span>
                </div>
                <div className="h-1.5 w-full rounded-full bg-slate-800/90 overflow-hidden">
                  <div
                    className={`h-full rounded-full ${idx === 0 ? theme.barFill : 'bg-slate-600'}`}
                    style={{ width: `${Math.min(100, Math.max(1, item.prob * 100))}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        )}

        {/* Verification Action Bar ("Is this correct?") */}
        <div className="mt-auto pt-3 border-t border-slate-800/80">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-semibold text-slate-200">Is this correct?</span>
            <span className="text-[11px] font-mono text-slate-400">
              Reprocesses: {attemptsUsed}/{maxAttempts}
            </span>
          </div>
          <div className="grid grid-cols-2 gap-2.5">
            <button
              type="button"
              data-testid={`yes-btn-${modelKey}`}
              onClick={() => onConfirmYes(modelKey)}
              disabled={anyReprocessing}
              className={`inline-flex items-center justify-center gap-1.5 rounded-xl px-3 py-2.5 text-xs font-semibold transition-all cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${
                confirmed
                  ? 'bg-emerald-500 text-slate-950 shadow-md shadow-emerald-500/20'
                  : 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/35 hover:bg-emerald-500 hover:text-slate-950'
              }`}
            >
              <Check className="h-4 w-4" />
              {confirmed ? 'Confirmed ✓' : 'Yes ✓'}
            </button>

            <button
              type="button"
              data-testid={`no-btn-${modelKey}`}
              onClick={() => onReprocessNo(modelKey)}
              disabled={capped || anyReprocessing}
              className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-amber-500/35 bg-amber-500/10 px-3 py-2.5 text-xs font-semibold text-amber-300 hover:bg-amber-500/20 transition-all cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
            >
              <RotateCcw className={`h-3.5 w-3.5 ${reprocessingThis ? 'animate-spin' : ''}`} />
              {reprocessingThis
                ? 'Refining...'
                : capped
                ? `Capped (${attemptsUsed}/${maxAttempts})`
                : `No — Reprocess (${attemptsUsed}/${maxAttempts})`}
            </button>
          </div>
        </div>

        {/* Deferred Metrics Drawer (STRICTLY HIDDEN UNTIL "Yes ✓" IS CLICKED) */}
        {confirmed && (
          <div
            data-testid={`metrics-panel-${modelKey}`}
            className="mt-2 pt-4 border-t border-slate-700/70 space-y-4 animate-fadeIn"
          >
            {/* Highlighted FLOPs Saved KPI */}
            <div className="rounded-xl bg-slate-900/95 border border-slate-800 p-3.5 flex items-center justify-between">
              <div>
                <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                  <Zap className="h-3.5 w-3.5 text-emerald-400" /> FLOPs Saved
                </div>
                <div className={`text-2xl font-extrabold font-mono mt-0.5 ${theme.kpiAccent}`}>
                  {m.flops_saved_pct.toFixed(2)}%
                </div>
                <div className="text-[11px] text-slate-400 font-mono">
                  {m.flops_saved_mflops.toFixed(2)} MFLOPs saved vs D12
                </div>
              </div>
              <div className="text-right">
                <div className="text-[11px] text-slate-400">Executed</div>
                <div className="text-sm font-bold font-mono text-white">
                  {m.executed_mflops.toFixed(2)} MFLOPs
                </div>
                {cumulativeMflops > m.executed_mflops + 0.05 && (
                  <div className="text-[10px] font-mono text-amber-300">
                    Session total: {cumulativeMflops.toFixed(1)}
                  </div>
                )}
              </div>
            </div>

            {/* 12-Block Depth Visualizer */}
            <div>
              <div className="flex items-center justify-between text-xs mb-1.5">
                <span className="text-slate-400 flex items-center gap-1">
                  <Layers className="h-3.5 w-3.5" /> Blocks Executed
                </span>
                <span className="font-mono font-semibold text-white">
                  {blocksUsed} / {totalBlocks} blocks
                </span>
              </div>
              <div className="grid grid-cols-12 gap-1">
                {Array.from({ length: totalBlocks }, (_, idx) => {
                  const active = idx < blocksUsed
                  return (
                    <div
                      key={idx}
                      title={`Block ${idx + 1}: ${active ? 'Executed' : 'Skipped'}`}
                      className={`h-3 rounded-sm transition-all ${
                        active ? theme.blockActive : 'bg-slate-800 border border-slate-700/60'
                      }`}
                    />
                  )
                })}
              </div>
            </div>

            {/* Latency, Speedup, Uncertainty Grid */}
            <div className="grid grid-cols-2 gap-2 text-xs">
              <div className="rounded-lg bg-slate-900/70 border border-slate-800/80 p-2.5">
                <div className="text-slate-400 flex items-center gap-1 text-[11px]">
                  <Clock className="h-3 w-3" /> GPU Latency
                </div>
                <div className="font-mono font-semibold text-white mt-0.5">
                  {m.gpu_latency_ms.toFixed(2)} ms
                </div>
              </div>
              <div className="rounded-lg bg-slate-900/70 border border-slate-800/80 p-2.5">
                <div className="text-slate-400 flex items-center gap-1 text-[11px]">
                  <Gauge className="h-3 w-3" /> Speedup vs Std
                </div>
                <div className="font-mono font-semibold text-white mt-0.5">
                  {m.speedup_vs_standard.toFixed(2)}×
                </div>
              </div>
              <div className="rounded-lg bg-slate-900/70 border border-slate-800/80 p-2.5">
                <div className="text-slate-400 text-[11px]">Prediction Margin</div>
                <div className="font-mono font-semibold text-white mt-0.5">
                  {(m.margin * 100).toFixed(1)}%
                </div>
              </div>
              <div className="rounded-lg bg-slate-900/70 border border-slate-800/80 p-2.5">
                <div className="text-slate-400 text-[11px]">Predictive Entropy</div>
                <div className="font-mono font-semibold text-white mt-0.5">
                  {m.entropy.toFixed(3)}
                </div>
              </div>
            </div>

            {/* Dynamic ViT Check Trace */}
            {modelKey === 'dynamic' && Array.isArray(m.checked_depths) && (
              <div className="rounded-xl bg-cyan-950/30 border border-cyan-500/25 p-3 text-xs space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-cyan-300">Sequential Exit Checks</span>
                  <span className="font-mono text-slate-300">θ = {m.confidence_threshold}</span>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {m.confidence_trace?.map((pt) => (
                    <span
                      key={pt.depth}
                      className={`rounded-md px-2 py-0.5 font-mono text-[11px] border ${
                        pt.depth === m.exit_depth
                          ? 'bg-cyan-500/20 text-cyan-200 border-cyan-400/40'
                          : 'bg-slate-900 text-slate-400 border-slate-700'
                      }`}
                    >
                      D{pt.depth}: {(pt.confidence * 100).toFixed(0)}%
                    </span>
                  ))}
                </div>
                <div className="text-[11px] text-slate-400">
                  Rejected head checks charged: <span className="font-mono text-slate-200">{m.rejected_head_checks}</span>
                </div>
              </div>
            )}

            {/* SKDR-ViT Exclusive Telemetry + Survival Curve */}
            {modelKey === 'skdr' && Array.isArray(m.survival_curve) && (
              <div className="rounded-xl bg-emerald-950/25 border border-emerald-500/30 p-3 space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-emerald-300 flex items-center gap-1.5">
                    <Activity className="h-3.5 w-3.5" /> Depth-2 Survival Curve S(d | x₂)
                  </span>
                  <span
                    className={`rounded-full px-2 py-0.5 text-[10px] font-semibold border ${
                      m.speculative_hit
                        ? 'bg-emerald-500/20 text-emerald-200 border-emerald-400/40'
                        : 'bg-amber-500/20 text-amber-200 border-amber-400/40'
                    }`}
                  >
                    {m.speculative_hit ? '1st-Try Speculative Hit' : 'Zero-Waste Course Corrected'}
                  </span>
                </div>

                <div className="h-32 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={m.survival_curve} margin={{ top: 8, right: 10, left: -24, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                      <XAxis
                        dataKey="depth"
                        tick={{ fill: '#94a3b8', fontSize: 10 }}
                        tickFormatter={(d) => `D${d}`}
                      />
                      <YAxis domain={[0, 1]} tick={{ fill: '#94a3b8', fontSize: 10 }} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0f172a',
                          border: '1px solid #334155',
                          borderRadius: '8px',
                          fontSize: '11px',
                        }}
                        formatter={(val) => [`${(Number(val) * 100).toFixed(1)}%`, 'S(d)']}
                        labelFormatter={(d) => `Depth ${d}`}
                      />
                      <ReferenceLine
                        y={m.tau}
                        stroke="#fbbf24"
                        strokeDasharray="4 4"
                        label={{ value: `τ=${m.tau}`, fill: '#fbbf24', fontSize: 10, position: 'insideTopRight' }}
                      />
                      <Line
                        type="monotone"
                        dataKey="prob"
                        stroke="#34d399"
                        strokeWidth={2.5}
                        dot={{ r: 3.5, fill: '#34d399' }}
                        activeDot={{ r: 5 }}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>

                <div className="grid grid-cols-2 gap-2 text-[11px] font-mono">
                  <div className="rounded-lg bg-slate-900/80 px-2.5 py-1.5 text-slate-300">
                    Jump: <span className="text-emerald-300">d̂₁=D{m.speculated_depth} → D{m.final_depth}</span>
                  </div>
                  <div className="rounded-lg bg-slate-900/80 px-2.5 py-1.5 text-slate-300">
                    Rel R(d̂₁): <span className="text-white">{m.calibrated_reliability.toFixed(3)}</span> vs γ={m.gamma}
                  </div>
                </div>
                <div className="text-[11px] text-slate-400">
                  Router overhead charged: <span className="font-mono text-slate-200">{m.router_mflops} MFLOPs</span> • Failed checks: <span className="font-mono text-slate-200">{m.failed_checks}</span>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

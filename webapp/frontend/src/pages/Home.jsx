import { useState } from 'react'
import { Link } from 'react-router-dom'
import {
  ArrowRight,
  ArrowDown,
  Cpu,
  Layers,
  Zap,
  ShieldCheck,
  Sparkles,
  CheckCircle2,
  FlaskConical,
  Users,
} from 'lucide-react'
import {
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  ZAxis,
  CartesianGrid,
  Tooltip,
  BarChart,
  Bar,
  Legend,
  Cell,
} from 'recharts'

const TRACK_BLOCKS = Array.from({ length: 12 }, (_, i) => i + 1)

const STAGES = [
  {
    stage: 'Stage 1',
    title: 'CIFAR-10 Proof of Concept',
    desc: 'Profiled a 10-block Reference ViT across 50,000 depth rows and forensically audited five Depth-2 difficulty estimators.',
  },
  {
    stage: 'Stage 2',
    title: 'Multi-Dataset & Safety Roadmap',
    desc: 'Addressed mentor feedback to scale beyond coarse datasets, eliminate underestimation risk, and target clinical imaging.',
  },
  {
    stage: 'Stage 3–4',
    title: 'CIFAR-100 & Combined Estimators',
    desc: 'Scaled to 120,000 profile rows across 100 fine-grained classes and benchmarked single vs. combined early routers.',
  },
  {
    stage: 'Stage 4B–4C',
    title: 'SKDR-ViT Breakthrough',
    desc: 'Introduced Anti-Procrastination Stop-Gradient Self-Distillation, Survival Curve Routing, Speculative Jumps, and Zero-Waste Course Correction.',
  },
  {
    stage: 'Stage 5',
    title: 'Clinical Oncology Validation',
    desc: 'Validated on PathMNIST-224 (external 50-patient colon cancer cohort) and DermaMNIST-224 (HAM10000 skin cancer stress test).',
  },
  {
    stage: 'Stage 6',
    title: 'Live GPU Comparison Web App',
    desc: 'Real-time FastAPI + CUDA + React workspace comparing Standard ViT, Dynamic ViT, and SKDR-ViT side-by-side.',
  },
]

const TEAM = [
  { id: '500126090', name: 'Saransh Sinha' },
  { id: '500119008', name: 'Krishna Kumar Maurya' },
  { id: '500125049', name: 'Charanjeet Singh' },
  { id: '500125711', name: 'Saurabh Chauhan' },
]

function groupColor(group = '') {
  const g = String(group).toLowerCase()
  if (g.includes('skdr')) return '#34d399'
  if (g.includes('blind')) return '#fbbf24'
  return '#94a3b8'
}

export default function Home({ health, research, researchError }) {
  const [activeTab, setActiveTab] = useState('pathmnist')
  const hl = research?.headline

  return (
    <div className="relative overflow-hidden">
      {/* Subtle Ambient Background Glow */}
      <div className="pointer-events-none absolute inset-x-0 -top-40 -z-10 flex justify-center">
        <div className="h-[440px] w-[760px] rounded-full bg-gradient-to-tr from-emerald-500/15 via-cyan-500/10 to-indigo-500/15 blur-3xl" />
      </div>

      {/* HERO SECTION */}
      <section id="overview" className="mx-auto max-w-7xl px-4 pt-16 pb-14 sm:px-6 lg:px-8 lg:pt-24 lg:pb-20">
        <div className="mx-auto max-w-4xl text-center">
          <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-4 py-1.5 text-xs font-semibold text-emerald-300 mb-6">
            <Sparkles className="h-3.5 w-3.5" />
            Adaptive Early-Exit Vision Transformers • GPU-Accelerated Research Demo
          </div>

          <h1 className="text-4xl sm:text-5xl lg:text-6xl font-extrabold tracking-tight text-white leading-[1.08]">
            Difficulty-Aware Dynamic Computation in{' '}
            <span className="bg-gradient-to-r from-emerald-400 via-cyan-400 to-indigo-400 bg-clip-text text-transparent">
              Vision Transformers
            </span>
          </h1>

          <p className="mt-6 text-base sm:text-lg text-slate-300 leading-relaxed max-w-3xl mx-auto">
            <strong className="text-white">SKDR-ViT</strong> predicts each image&apos;s required Transformer depth
            after just two blocks, speculatively jumps past redundant layers, and verifies calibrated reliability
            with zero wasted computation—delivering live GPU efficiency gains over both fixed Standard ViT and
            conventional Dynamic ViT baselines.
          </p>

          <div className="mt-9 flex flex-wrap items-center justify-center gap-4">
            <Link
              to="/predict"
              data-testid="hero-try-it-out"
              className="inline-flex items-center gap-2 rounded-xl bg-emerald-500 px-7 py-3.5 text-sm sm:text-base font-bold text-slate-950 shadow-xl shadow-emerald-500/25 hover:bg-emerald-400 transition-all"
            >
              Try It Out
              <ArrowRight className="h-4 w-4" />
            </Link>
            <a
              href="#benchmarks"
              className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-900/70 px-6 py-3.5 text-sm sm:text-base font-semibold text-slate-200 hover:border-slate-500 hover:text-white transition-all"
            >
              Explore Research
              <ArrowDown className="h-4 w-4" />
            </a>
          </div>
        </div>

        {/* Verified Headline Stat Strip (Strictly populated from /api/research-metrics CSVs) */}
        <div className="mt-14 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {hl ? (
            <>
              <div className="glass-panel rounded-2xl p-5">
                <div className="text-xs font-semibold uppercase tracking-wider text-emerald-400">
                  PathMNIST-224 Ultra-Safe
                </div>
                <div className="mt-2 text-3xl font-extrabold font-mono text-white">
                  {hl.pathmnist.flops_saved_pct}%
                </div>
                <div className="mt-1 text-xs text-slate-400">
                  Real FLOPs Saved ({hl.pathmnist.avg_blocks} avg blocks vs 12)
                </div>
              </div>

              <div className="glass-panel rounded-2xl p-5">
                <div className="text-xs font-semibold uppercase tracking-wider text-cyan-400">
                  Beats Full 12-Block ViT
                </div>
                <div className="mt-2 text-3xl font-extrabold font-mono text-white">
                  +{hl.pathmnist.delta_vs_d12_pct}%
                </div>
                <div className="mt-1 text-xs text-slate-400">
                  Top-1 Accuracy ({hl.pathmnist.top1_acc_pct}% vs {hl.pathmnist.d12_top1_acc_pct}% D12)
                </div>
              </div>

              <div className="glass-panel rounded-2xl p-5">
                <div className="text-xs font-semibold uppercase tracking-wider text-indigo-400">
                  DermaMNIST-224 Zero-Drop
                </div>
                <div className="mt-2 text-3xl font-extrabold font-mono text-white">
                  {hl.dermamnist.flops_saved_pct}%
                </div>
                <div className="mt-1 text-xs text-slate-400">
                  FLOPs Saved ({hl.dermamnist.top1_acc_pct}% Top-1 • D12 ref: {hl.dermamnist.d12_top1_acc_pct}%)
                </div>
              </div>

              <div className="glass-panel rounded-2xl p-5">
                <div className="text-xs font-semibold uppercase tracking-wider text-amber-400">
                  Research Coverage
                </div>
                <div className="mt-2 text-3xl font-extrabold font-mono text-white">
                  {hl.datasets_benchmarked} Datasets
                </div>
                <div className="mt-1 text-xs text-slate-400">
                  PathMNIST • DermaMNIST • CIFAR-100 • CIFAR-10
                </div>
              </div>
            </>
          ) : (
            Array.from({ length: 4 }).map((_, i) => (
              <div key={i} className="glass-panel rounded-2xl p-5 animate-pulse h-28" />
            ))
          )}
        </div>
      </section>

      {/* SECTION 1: HOW IT WORKS */}
      <section id="how" className="border-t border-slate-800/80 bg-slate-900/35 py-20">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="max-w-3xl">
            <span className="text-xs font-semibold uppercase tracking-widest text-emerald-400">
              Architecture & Mechanism
            </span>
            <h2 className="mt-2 text-3xl sm:text-4xl font-bold text-white tracking-tight">
              How SKDR-ViT Outperforms Standard &amp; Conventional Dynamic ViTs
            </h2>
            <p className="mt-3 text-slate-300 text-sm sm:text-base">
              Standard ViTs waste compute running every simple image through all 12 blocks. Conventional Dynamic
              ViTs check exit heads sequentially at every layer or exit blindly at Depth 2 with high underestimation
              risk. SKDR-ViT combines early survival prediction, speculative skipping, and zero-waste verification.
            </p>
          </div>

          {/* 3-Track Visual Architecture Comparison */}
          <div className="mt-10 grid grid-cols-1 lg:grid-cols-3 gap-5">
            {/* Track 1: Standard ViT */}
            <div className="glass-panel rounded-2xl p-5 border border-slate-700/80">
              <div className="flex items-center justify-between mb-3">
                <span className="font-bold text-slate-200">1. Standard ViT</span>
                <span className="text-xs font-mono text-slate-400">Fixed 12 / 12 Blocks</span>
              </div>
              <div className="grid grid-cols-12 gap-1 my-4">
                {TRACK_BLOCKS.map((b) => (
                  <div key={b} className="h-7 rounded bg-slate-500/80 flex items-center justify-center text-[10px] font-mono text-slate-950 font-bold">
                    {b}
                  </div>
                ))}
              </div>
              <p className="text-xs text-slate-400 leading-relaxed">
                Uniform compute regardless of image complexity. Easy empty background slides incur the exact same
                cost as difficult malignant lesions.
              </p>
            </div>

            {/* Track 2: Dynamic ViT */}
            <div className="glass-panel rounded-2xl p-5 border border-cyan-500/35">
              <div className="flex items-center justify-between mb-3">
                <span className="font-bold text-cyan-300">2. Dynamic ViT</span>
                <span className="text-xs font-mono text-cyan-400">Sequential Head Checks</span>
              </div>
              <div className="grid grid-cols-12 gap-1 my-4">
                {TRACK_BLOCKS.map((b) => {
                  const active = b <= 6
                  const checked = b === 2 || b === 4 || b === 6
                  return (
                    <div
                      key={b}
                      className={`h-7 rounded flex items-center justify-center text-[10px] font-mono font-bold ${
                        checked
                          ? 'bg-cyan-400 text-slate-950 ring-2 ring-amber-400/70'
                          : active
                          ? 'bg-cyan-500/60 text-slate-950'
                          : 'bg-slate-800 text-slate-600'
                      }`}
                    >
                      {b}
                    </div>
                  )
                })}
              </div>
              <p className="text-xs text-slate-400 leading-relaxed">
                Evaluates intermediate classifiers step-by-step until raw confidence exceeds a threshold. Raw
                uncalibrated confidence can prematurely exit on hard images.
              </p>
            </div>

            {/* Track 3: SKDR-ViT */}
            <div className="glass-panel rounded-2xl p-5 border border-emerald-500/45 shadow-lg shadow-emerald-500/10">
              <div className="flex items-center justify-between mb-3">
                <span className="font-bold text-emerald-300">3. SKDR-ViT (Our Model)</span>
                <span className="text-xs font-mono text-emerald-400">Speculative Jump + Verify</span>
              </div>
              <div className="grid grid-cols-12 gap-1 my-4">
                {TRACK_BLOCKS.map((b) => {
                  const isD2 = b === 2
                  const isJumpTarget = b === 4
                  const active = b <= 4
                  return (
                    <div
                      key={b}
                      className={`h-7 rounded flex items-center justify-center text-[10px] font-mono font-bold ${
                        isJumpTarget
                          ? 'bg-emerald-400 text-slate-950 ring-2 ring-emerald-200'
                          : isD2
                          ? 'bg-amber-400 text-slate-950'
                          : active
                          ? 'bg-emerald-500/65 text-slate-950'
                          : 'bg-slate-800 text-slate-600'
                      }`}
                    >
                      {b}
                    </div>
                  )
                })}
              </div>
              <p className="text-xs text-slate-400 leading-relaxed">
                Predicts the full 6-point survival curve at Block 2, jumps directly to target depth d̂₁ with zero
                intermediate head checks, and course-corrects without recomputing blocks if reliability R(d̂₁) &lt; γ.
              </p>
            </div>
          </div>

          {/* 4-Step SKDR Pipeline Cards */}
          <div className="mt-8 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            {[
              {
                icon: FlaskConical,
                step: 'Step 01',
                title: 'Anti-Procrastination Self-Distillation',
                desc: 'Stop-gradient KL self-distillation teaches shallow blocks to build discriminative features early instead of procrastinating until Block 12.',
              },
              {
                icon: Cpu,
                step: 'Step 02',
                title: 'Depth-2 Hybrid Survival Router',
                desc: 'Concatenates the 192D [CLS] token, Depth-2 logits, and 10 uncertainty statistics into a lightweight MLP predicting correctness survival S(d | x₂).',
              },
              {
                icon: Zap,
                step: 'Step 03',
                title: 'Speculative Depth Jump',
                desc: 'Jumps directly from Block 2 to the earliest depth meeting S(d̂₁) ≥ τ, skipping all intermediate exit head computations along the way.',
              },
              {
                icon: ShieldCheck,
                step: 'Step 04',
                title: 'Zero-Waste Course Correction',
                desc: 'A per-depth logistic calibrator checks R(d̂₁) ≥ γ. If uncertain, existing tokens continue forward seamlessly with zero wasted block FLOPs.',
              },
            ].map((item) => {
              const Icon = item.icon
              return (
                <div key={item.step} className="glass-panel rounded-2xl p-5 flex flex-col gap-2.5">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-mono font-bold text-emerald-400">{item.step}</span>
                    <div className="h-8 w-8 rounded-lg bg-emerald-500/10 border border-emerald-500/25 flex items-center justify-center text-emerald-300">
                      <Icon className="h-4 w-4" />
                    </div>
                  </div>
                  <h3 className="text-sm font-bold text-white">{item.title}</h3>
                  <p className="text-xs text-slate-400 leading-relaxed">{item.desc}</p>
                </div>
              )
            })}
          </div>
        </div>
      </section>

      {/* SECTION 2: RESEARCH PROGRESS ACROSS DATASETS */}
      <section id="benchmarks" className="border-t border-slate-800/80 py-20">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
            <div>
              <span className="text-xs font-semibold uppercase tracking-widest text-cyan-400">
                Verified Experimental Progress
              </span>
              <h2 className="mt-2 text-3xl sm:text-4xl font-bold text-white tracking-tight">
                Research Benchmarks Across Datasets
              </h2>
              <p className="mt-2 text-sm text-slate-400">
                Every chart and metric below is parsed live from the repository&apos;s verified experimental CSV
                artifacts.
              </p>
            </div>

            <div className="flex flex-wrap gap-2">
              {[
                { key: 'pathmnist', label: 'PathMNIST-224' },
                { key: 'dermamnist', label: 'DermaMNIST-224' },
                { key: 'cifar100', label: 'CIFAR-100' },
                { key: 'cifar10', label: 'CIFAR-10' },
              ].map((tab) => (
                <button
                  key={tab.key}
                  type="button"
                  onClick={() => setActiveTab(tab.key)}
                  className={`rounded-xl px-4 py-2 text-xs font-semibold transition-all cursor-pointer border ${
                    activeTab === tab.key
                      ? 'bg-emerald-500 text-slate-950 border-emerald-400 shadow-md shadow-emerald-500/20'
                      : 'bg-slate-900/80 text-slate-300 border-slate-700 hover:border-slate-500'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>

          {researchError && (
            <div className="mt-6 rounded-xl border border-rose-500/35 bg-rose-500/10 p-4 text-sm text-rose-300">
              {researchError}
            </div>
          )}

          {research && (
            <div className="mt-8 space-y-6">
              {/* Dataset Meta Header */}
              <div className="glass-panel rounded-2xl p-5 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
                <div>
                  <h3 className="text-lg font-bold text-white">{research[activeTab].meta.title}</h3>
                  <p className="text-xs text-slate-300 mt-1">{research[activeTab].meta.cohort}</p>
                  <p className="text-xs text-emerald-300 mt-1.5">{research[activeTab].meta.highlight}</p>
                </div>
                <div className="text-xs font-mono text-slate-400 lg:text-right space-y-1 shrink-0">
                  <div>{research[activeTab].meta.backbone}</div>
                  <div>{research[activeTab].meta.router}</div>
                </div>
              </div>

              {/* TAB 1: PathMNIST-224 */}
              {activeTab === 'pathmnist' && (
                <>
                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                    <div className="glass-panel rounded-2xl p-5">
                      <h4 className="text-sm font-bold text-white mb-1">
                        Accuracy vs. Real FLOPs Saved (Pareto Frontier)
                      </h4>
                      <p className="text-xs text-slate-400 mb-4">
                        External 50-patient hospital test cohort (Emerald = SKDR-ViT, Slate = Static, Amber = Blind D2)
                      </p>
                      <div className="h-72">
                        <ResponsiveContainer width="100%" height="100%">
                          <ScatterChart margin={{ top: 10, right: 20, bottom: 18, left: 0 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                            <XAxis
                              type="number"
                              dataKey="Real FLOPs Saved (%)"
                              name="FLOPs Saved"
                              unit="%"
                              domain={[0, 85]}
                              tick={{ fill: '#94a3b8', fontSize: 11 }}
                              label={{ value: 'Real FLOPs Saved (%)', position: 'bottom', fill: '#94a3b8', fontSize: 11 }}
                            />
                            <YAxis
                              type="number"
                              dataKey="Top1 Acc (%)"
                              name="Top-1 Accuracy"
                              unit="%"
                              domain={[88, 97]}
                              tick={{ fill: '#94a3b8', fontSize: 11 }}
                            />
                            <ZAxis range={[90, 90]} />
                            <Tooltip
                              cursor={{ strokeDasharray: '3 3' }}
                              contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: '10px', fontSize: '12px' }}
                              formatter={(val, name) => [`${val}%`, name]}
                              labelFormatter={(_, payload) => payload?.[0]?.payload?.Method || ''}
                            />
                            <Scatter data={research.pathmnist.benchmark}>
                              {research.pathmnist.benchmark.map((row, idx) => (
                                <Cell key={idx} fill={groupColor(row.Group)} />
                              ))}
                            </Scatter>
                          </ScatterChart>
                        </ResponsiveContainer>
                      </div>
                    </div>

                    <div className="glass-panel rounded-2xl p-5">
                      <h4 className="text-sm font-bold text-white mb-1">
                        Per-Tissue Adaptive Compute Allocation
                      </h4>
                      <p className="text-xs text-slate-400 mb-4">
                        Average Transformer blocks executed per tissue type (Rose = Malignant, Emerald = Benign)
                      </p>
                      <div className="h-72">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart
                            data={research.pathmnist.per_tissue}
                            layout="vertical"
                            margin={{ top: 5, right: 20, left: 20, bottom: 5 }}
                          >
                            <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                            <XAxis type="number" domain={[0, 8]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                            <YAxis
                              type="category"
                              dataKey="tissue_name"
                              width={140}
                              tick={{ fill: '#cbd5e1', fontSize: 10 }}
                            />
                            <Tooltip
                              contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: '10px', fontSize: '12px' }}
                              formatter={(v) => [`${v} blocks`, 'Avg Executed']}
                            />
                            <Bar dataKey="avg_executed_blocks" radius={[0, 6, 6, 0]}>
                              {research.pathmnist.per_tissue.map((row, idx) => (
                                <Cell key={idx} fill={row.is_malignant ? '#fb7185' : '#34d399'} />
                              ))}
                            </Bar>
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  </div>

                  <div className="glass-panel rounded-2xl overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-900/90 text-slate-400 uppercase tracking-wider border-b border-slate-800">
                        <tr>
                          <th className="px-4 py-3">Method</th>
                          <th className="px-4 py-3">Top-1 Acc (%)</th>
                          <th className="px-4 py-3">Δ vs D12</th>
                          <th className="px-4 py-3">Tumor-8 Recall</th>
                          <th className="px-4 py-3">Malignant FNR</th>
                          <th className="px-4 py-3">Avg Blocks</th>
                          <th className="px-4 py-3">FLOPs Saved (%)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/70 font-mono">
                        {research.pathmnist.benchmark.map((row, idx) => (
                          <tr key={idx} className={row.Group === 'SKDR-ViT' ? 'bg-emerald-500/5 text-emerald-100' : 'text-slate-300'}>
                            <td className="px-4 py-2.5 font-sans font-medium">{row.Method}</td>
                            <td className="px-4 py-2.5">{row['Top1 Acc (%)']}%</td>
                            <td className="px-4 py-2.5">{row['Delta vs D12'] > 0 ? `+${row['Delta vs D12']}` : row['Delta vs D12']}%</td>
                            <td className="px-4 py-2.5">{row['Tumor-8 Recall (%)']}%</td>
                            <td className="px-4 py-2.5">{row['Malignant FNR (%)']}%</td>
                            <td className="px-4 py-2.5">{row['Avg Blocks']}</td>
                            <td className="px-4 py-2.5 font-bold">{row['Real FLOPs Saved (%)']}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}

              {/* TAB 2: DermaMNIST-224 */}
              {activeTab === 'dermamnist' && (
                <>
                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                    <div className="glass-panel rounded-2xl p-5">
                      <h4 className="text-sm font-bold text-white mb-1">
                        Melanoma Recall vs. Real FLOPs Saved
                      </h4>
                      <p className="text-xs text-slate-400 mb-4">
                        CSV-backed official test split comparison (Reference D12 vs Val-Tuned SKDR-ViT rows)
                      </p>
                      <div className="h-72">
                        <ResponsiveContainer width="100%" height="100%">
                          <ScatterChart margin={{ top: 10, right: 20, bottom: 18, left: 0 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                            <XAxis
                              type="number"
                              dataKey="Real FLOPs Saved (%)"
                              name="FLOPs Saved"
                              unit="%"
                              domain={[0, 85]}
                              tick={{ fill: '#94a3b8', fontSize: 11 }}
                              label={{ value: 'Real FLOPs Saved (%)', position: 'bottom', fill: '#94a3b8', fontSize: 11 }}
                            />
                            <YAxis
                              type="number"
                              dataKey="Melanoma Recall (%)"
                              name="Melanoma Recall"
                              unit="%"
                              domain={[40, 82]}
                              tick={{ fill: '#94a3b8', fontSize: 11 }}
                            />
                            <ZAxis range={[90, 90]} />
                            <Tooltip
                              contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: '10px', fontSize: '12px' }}
                              formatter={(val, name) => [`${val}%`, name]}
                              labelFormatter={(_, payload) => payload?.[0]?.payload?.Method || ''}
                            />
                            <Scatter data={research.dermamnist.benchmark}>
                              {research.dermamnist.benchmark.map((row, idx) => (
                                <Cell key={idx} fill={groupColor(row.Group)} />
                              ))}
                            </Scatter>
                          </ScatterChart>
                        </ResponsiveContainer>
                      </div>
                    </div>

                    <div className="glass-panel rounded-2xl p-5">
                      <h4 className="text-sm font-bold text-white mb-1">
                        Per-Lesion Adaptive Compute Allocation
                      </h4>
                      <p className="text-xs text-slate-400 mb-4">
                        Average executed blocks per dermatology lesion class (Rose = Malignant, Cyan = Benign)
                      </p>
                      <div className="h-72">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart
                            data={research.dermamnist.per_lesion}
                            layout="vertical"
                            margin={{ top: 5, right: 20, left: 20, bottom: 5 }}
                          >
                            <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                            <XAxis type="number" domain={[0, 8]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                            <YAxis
                              type="category"
                              dataKey="lesion_name"
                              width={150}
                              tick={{ fill: '#cbd5e1', fontSize: 10 }}
                            />
                            <Tooltip
                              contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: '10px', fontSize: '12px' }}
                              formatter={(v) => [`${v} blocks`, 'Avg Executed']}
                            />
                            <Bar dataKey="avg_executed_blocks" radius={[0, 6, 6, 0]}>
                              {research.dermamnist.per_lesion.map((row, idx) => (
                                <Cell key={idx} fill={row.is_malignant ? '#fb7185' : '#22d3ee'} />
                              ))}
                            </Bar>
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  </div>

                  <div className="glass-panel rounded-2xl overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-900/90 text-slate-400 uppercase tracking-wider border-b border-slate-800">
                        <tr>
                          <th className="px-4 py-3">Method</th>
                          <th className="px-4 py-3">Top-1 Acc (%)</th>
                          <th className="px-4 py-3">Balanced Acc</th>
                          <th className="px-4 py-3">Melanoma Recall</th>
                          <th className="px-4 py-3">Malignant Sens</th>
                          <th className="px-4 py-3">Avg Blocks</th>
                          <th className="px-4 py-3">FLOPs Saved (%)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/70 font-mono">
                        {research.dermamnist.benchmark.map((row, idx) => (
                          <tr key={idx} className={row.Group === 'SKDR-ViT' ? 'bg-emerald-500/5 text-emerald-100' : 'text-slate-300'}>
                            <td className="px-4 py-2.5 font-sans font-medium">{row.Method}</td>
                            <td className="px-4 py-2.5">{row['Top1 Acc (%)']}%</td>
                            <td className="px-4 py-2.5">{row['Balanced Acc (%)']}%</td>
                            <td className="px-4 py-2.5">{row['Melanoma Recall (%)']}%</td>
                            <td className="px-4 py-2.5">{row['Malignant Sens (%)']}%</td>
                            <td className="px-4 py-2.5">{row['Avg Blocks']}</td>
                            <td className="px-4 py-2.5 font-bold">{row['Real FLOPs Saved (%)']}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}

              {/* TAB 3: CIFAR-100 */}
              {activeTab === 'cifar100' && (
                <>
                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                    <div className="glass-panel rounded-2xl p-5">
                      <h4 className="text-sm font-bold text-white mb-1">
                        Anti-Procrastination Self-Distillation Gain by Depth
                      </h4>
                      <p className="text-xs text-slate-400 mb-4">
                        Non-Distilled vs. Self-Distilled accuracy across intermediate exits
                      </p>
                      <div className="h-72">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart data={research.cifar100.distillation} margin={{ top: 10, right: 16, left: 0, bottom: 5 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                            <XAxis dataKey="depth" tickFormatter={(d) => `D${d}`} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                            <YAxis domain={[0, 100]} unit="%" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                            <Tooltip
                              contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: '10px', fontSize: '12px' }}
                            />
                            <Legend wrapperStyle={{ fontSize: '12px' }} />
                            <Bar dataKey="nondistilled_acc_pct" name="Non-Distilled (%)" fill="#64748b" radius={[4, 4, 0, 0]} />
                            <Bar dataKey="distilled_acc_pct" name="Self-Distilled (%)" fill="#34d399" radius={[4, 4, 0, 0]} />
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </div>

                    <div className="glass-panel rounded-2xl p-5">
                      <h4 className="text-sm font-bold text-white mb-1">
                        Master Comparison: Top-1 Accuracy vs. Real FLOPs Saved
                      </h4>
                      <p className="text-xs text-slate-400 mb-4">
                        Unfiltered CIFAR-100 test split (Emerald = Full SKDR-ViT, Slate = Static, Amber = Blind D2)
                      </p>
                      <div className="h-72">
                        <ResponsiveContainer width="100%" height="100%">
                          <ScatterChart margin={{ top: 10, right: 20, bottom: 18, left: 0 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                            <XAxis
                              type="number"
                              dataKey="real_flops_saved_pct"
                              name="FLOPs Saved"
                              unit="%"
                              domain={[0, 85]}
                              tick={{ fill: '#94a3b8', fontSize: 11 }}
                              label={{ value: 'Real FLOPs Saved (%)', position: 'bottom', fill: '#94a3b8', fontSize: 11 }}
                            />
                            <YAxis
                              type="number"
                              dataKey="top1_accuracy_pct"
                              name="Top-1 Accuracy"
                              unit="%"
                              domain={[30, 92]}
                              tick={{ fill: '#94a3b8', fontSize: 11 }}
                            />
                            <ZAxis range={[90, 90]} />
                            <Tooltip
                              contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: '10px', fontSize: '12px' }}
                              formatter={(val, name) => [`${val}%`, name]}
                              labelFormatter={(_, payload) => payload?.[0]?.payload?.method || ''}
                            />
                            <Scatter data={research.cifar100.skdr_master}>
                              {research.cifar100.skdr_master.map((row, idx) => (
                                <Cell key={idx} fill={groupColor(row.group)} />
                              ))}
                            </Scatter>
                          </ScatterChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  </div>

                  <div className="glass-panel rounded-2xl overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-900/90 text-slate-400 uppercase tracking-wider border-b border-slate-800">
                        <tr>
                          <th className="px-4 py-3">Method</th>
                          <th className="px-4 py-3">Top-1 Acc (%)</th>
                          <th className="px-4 py-3">Δ vs D12</th>
                          <th className="px-4 py-3">Acc Retained</th>
                          <th className="px-4 py-3">Underest (%)</th>
                          <th className="px-4 py-3">Avg Blocks</th>
                          <th className="px-4 py-3">FLOPs Saved (%)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/70 font-mono">
                        {research.cifar100.skdr_master.map((row, idx) => (
                          <tr key={idx} className={String(row.group).includes('SKDR') ? 'bg-emerald-500/5 text-emerald-100' : 'text-slate-300'}>
                            <td className="px-4 py-2.5 font-sans font-medium">{row.method}</td>
                            <td className="px-4 py-2.5">{row.top1_accuracy_pct}%</td>
                            <td className="px-4 py-2.5">{row.delta_vs_own_d12_pct}%</td>
                            <td className="px-4 py-2.5">{row.acc_retained_on_valid_pct}%</td>
                            <td className="px-4 py-2.5">{row.underest_on_valid_pct}%</td>
                            <td className="px-4 py-2.5">{row.avg_blocks_executed}</td>
                            <td className="px-4 py-2.5 font-bold">{row.real_flops_saved_pct}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}

              {/* TAB 4: CIFAR-10 */}
              {activeTab === 'cifar10' && (
                <>
                  <div className="glass-panel rounded-2xl p-5">
                    <h4 className="text-sm font-bold text-white mb-1">
                      Depth-2 Difficulty Estimators: Exact Depth Accuracy &amp; FLOPs Saved
                    </h4>
                    <p className="text-xs text-slate-400 mb-4">
                      Forensically audited held-out test split comparison across 5 single estimators
                    </p>
                    <div className="h-72">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={research.cifar10.estimators} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                          <XAxis dataKey="estimator" tick={{ fill: '#cbd5e1', fontSize: 11 }} />
                          <YAxis domain={[0, 75]} unit="%" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                          <Tooltip
                            contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: '10px', fontSize: '12px' }}
                          />
                          <Legend wrapperStyle={{ fontSize: '12px' }} />
                          <Bar dataKey="exact_depth_accuracy_pct" name="Exact Depth Acc (%)" fill="#22d3ee" radius={[5, 5, 0, 0]} />
                          <Bar dataKey="flops_saved_pct" name="FLOPs Saved (%)" fill="#34d399" radius={[5, 5, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  <div className="glass-panel rounded-2xl overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-900/90 text-slate-400 uppercase tracking-wider border-b border-slate-800">
                        <tr>
                          <th className="px-4 py-3">Estimator</th>
                          <th className="px-4 py-3">Exact Depth Acc (%)</th>
                          <th className="px-4 py-3">MAE (Blocks)</th>
                          <th className="px-4 py-3">Underest (%)</th>
                          <th className="px-4 py-3">Overest (%)</th>
                          <th className="px-4 py-3">FLOPs Saved (%)</th>
                          <th className="px-4 py-3">Acc Retained (%)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/70 font-mono">
                        {research.cifar10.estimators.map((row, idx) => (
                          <tr key={idx} className={row.estimator === 'Learned MLP' ? 'bg-emerald-500/5 text-emerald-100' : 'text-slate-300'}>
                            <td className="px-4 py-2.5 font-sans font-medium">{row.estimator}</td>
                            <td className="px-4 py-2.5 font-bold">{row.exact_depth_accuracy_pct}%</td>
                            <td className="px-4 py-2.5">{row.made}</td>
                            <td className="px-4 py-2.5">{row.underestimate_rate_pct}%</td>
                            <td className="px-4 py-2.5">{row.overestimate_rate_pct}%</td>
                            <td className="px-4 py-2.5">{row.flops_saved_pct}%</td>
                            <td className="px-4 py-2.5">{row.accuracy_retained_pct}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
            </div>
          )}
        </div>
      </section>

      {/* SECTION 3: PROJECT TIMELINE, TEAM & FOOTER CTA */}
      <section className="border-t border-slate-800/80 bg-slate-900/35 py-20">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="max-w-2xl">
            <span className="text-xs font-semibold uppercase tracking-widest text-indigo-400">
              Engineering Milestones
            </span>
            <h2 className="mt-2 text-3xl font-bold text-white tracking-tight">
              Research Lifecycle: Stage 1 to Live GPU Deployment
            </h2>
          </div>

          <div className="mt-8 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {STAGES.map((st) => (
              <div key={st.stage} className="glass-panel rounded-2xl p-5 flex flex-col gap-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-mono font-bold text-emerald-400">{st.stage}</span>
                  <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                </div>
                <h3 className="text-sm font-bold text-white">{st.title}</h3>
                <p className="text-xs text-slate-400 leading-relaxed">{st.desc}</p>
              </div>
            ))}
          </div>

          {/* Team & Mentor Credits */}
          <div className="mt-12 glass-panel rounded-2xl p-6 sm:p-8 flex flex-col lg:flex-row lg:items-center justify-between gap-6">
            <div>
              <div className="inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                <Users className="h-4 w-4 text-cyan-400" />
                University of Petroleum and Energy Studies (UPES) • Major Project
              </div>
              <h3 className="mt-2 text-xl font-bold text-white">Research &amp; Engineering Team</h3>
              <p className="mt-1 text-xs text-slate-400">
                Mentored by <span className="text-emerald-300 font-semibold">Dr. Vidyanand Mishra</span>
              </p>
              <div className="mt-4 flex flex-wrap gap-2.5">
                {TEAM.map((member) => (
                  <div
                    key={member.id}
                    className="rounded-xl border border-slate-700/80 bg-slate-900/80 px-3.5 py-2 text-xs"
                  >
                    <span className="font-semibold text-white">{member.name}</span>
                    <span className="ml-2 font-mono text-slate-400">{member.id}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="shrink-0">
              <Link
                to="/predict"
                className="inline-flex items-center gap-2 rounded-xl bg-emerald-500 px-6 py-3.5 text-sm font-bold text-slate-950 shadow-xl shadow-emerald-500/20 hover:bg-emerald-400 transition-all"
              >
                Try It Out on GPU
                <ArrowRight className="h-4 w-4" />
              </Link>
              {health?.cuda_available && (
                <div className="mt-2 text-[11px] font-mono text-slate-400 text-center">
                  Running live on {health.gpu_name}
                </div>
              )}
            </div>
          </div>
        </div>
      </section>
    </div>
  )
}

import { useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  ArrowLeft,
  Upload,
  Sparkles,
  AlertTriangle,
  Cpu,
  Image as ImageIcon,
  Play,
  RefreshCw,
  BarChart3,
} from 'lucide-react'
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Cell,
} from 'recharts'
import ResultCard from '../components/ResultCard.jsx'
import {
  fetchDomains,
  fetchSamples,
  predictImage,
  reprocessImage,
} from '../api.js'

const MAX_BYTES = 10 * 1024 * 1024
const ACCEPTED_TYPES = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp', 'image/bmp']

export default function Predict({ health }) {
  const [domains, setDomains] = useState([])
  const [selectedDomain, setSelectedDomain] = useState('general_in21k')
  const [selectedPreset, setSelectedPreset] = useState('')
  const [samples, setSamples] = useState([])

  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [imgDimensions, setImgDimensions] = useState(null)
  const [dragActive, setDragActive] = useState(false)

  const [loading, setLoading] = useState(false)
  const [reprocessingModel, setReprocessingModel] = useState(null)
  const [error, setError] = useState(null)

  const [sessionId, setSessionId] = useState(null)
  const [attempt, setAttempt] = useState(0)
  const [maxAttempts, setMaxAttempts] = useState(5)
  const [capped, setCapped] = useState(false)
  const [refinementMode, setRefinementMode] = useState(null)
  const [results, setResults] = useState(null)
  const [cumulativeMflops, setCumulativeMflops] = useState({ standard: 0, dynamic: 0, skdr: 0 })
  const [confirmed, setConfirmed] = useState({ standard: false, dynamic: false, skdr: false })

  const fileInputRef = useRef(null)

  useEffect(() => {
    fetchDomains()
      .then((data) => {
        const list = data.domains || []
        setDomains(list)
        if (list.length > 0) {
          const def = list.find((d) => d.key === 'general_in21k') || list[0]
          setSelectedDomain(def.key)
          setSelectedPreset(def.default_preset)
        }
      })
      .catch((err) => setError(err.message || 'Failed to load domains'))
  }, [])

  const currentDomainObj = useMemo(
    () => domains.find((d) => d.key === selectedDomain) || null,
    [domains, selectedDomain],
  )

  useEffect(() => {
    if (!selectedDomain) return
    fetchSamples(selectedDomain)
      .then((data) => setSamples(data.samples || []))
      .catch(() => setSamples([]))
  }, [selectedDomain])

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  function handleDomainChange(newKey) {
    setSelectedDomain(newKey)
    const found = domains.find((d) => d.key === newKey)
    if (found) {
      setSelectedPreset(found.default_preset)
    }
    setResults(null)
    setSessionId(null)
    setAttempt(0)
    setCapped(false)
    setRefinementMode(null)
    setConfirmed({ standard: false, dynamic: false, skdr: false })
  }

  async function runInitialPrediction(targetFile, domainKey, presetName) {
    if (!targetFile) return
    setError(null)
    setLoading(true)
    setResults(null)
    setSessionId(null)
    setAttempt(0)
    setCapped(false)
    setRefinementMode(null)
    setConfirmed({ standard: false, dynamic: false, skdr: false })

    try {
      const data = await predictImage({
        file: targetFile,
        domain: domainKey || selectedDomain,
        preset: presetName || selectedPreset,
      })
      setSessionId(data.session_id)
      setAttempt(data.attempt)
      setMaxAttempts(data.max_attempts)
      setCapped(data.attempt >= data.max_attempts)
      setRefinementMode(data.refinement_mode)
      setResults(data.results)
      setCumulativeMflops(data.cumulative_mflops || { standard: 0, dynamic: 0, skdr: 0 })
      if (data.image_info) {
        setImgDimensions({ width: data.image_info.width, height: data.image_info.height })
      }
    } catch (err) {
      setError(err.message || 'GPU inference failed')
    } finally {
      setLoading(false)
    }
  }

  function acceptNewFile(incoming) {
    if (!incoming) return
    setError(null)
    if (incoming.type && !ACCEPTED_TYPES.includes(incoming.type.toLowerCase())) {
      setError('Unsupported file type. Please upload JPG, PNG, WEBP, or BMP.')
      return
    }
    if (incoming.size > MAX_BYTES) {
      setError('File exceeds maximum size of 10 MB.')
      return
    }
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    const objUrl = URL.createObjectURL(incoming)
    setFile(incoming)
    setPreviewUrl(objUrl)
    setImgDimensions(null)
    runInitialPrediction(incoming, selectedDomain, selectedPreset)
  }

  async function handleSampleClick(sample) {
    try {
      setError(null)
      const res = await fetch(sample.url)
      const blob = await res.blob()
      const sampleFile = new File([blob], sample.filename, { type: blob.type || 'image/png' })
      acceptNewFile(sampleFile)
    } catch (err) {
      setError(`Failed to load sample image: ${err.message}`)
    }
  }

  function handleConfirmYes(modelKey) {
    setConfirmed((prev) => ({ ...prev, [modelKey]: true }))
  }

  async function handleReprocessNo(modelKey) {
    if (!sessionId || capped || reprocessingModel) return
    setError(null)
    setReprocessingModel(modelKey)
    try {
      const data = await reprocessImage({
        sessionId,
        domain: selectedDomain,
        preset: selectedPreset,
        models: [modelKey],
      })
      setAttempt(data.attempt)
      setMaxAttempts(data.max_attempts)
      setCapped(data.attempt >= data.max_attempts)
      setRefinementMode(data.refinement_mode)
      setCumulativeMflops(data.cumulative_mflops || cumulativeMflops)
      setResults((prev) => ({
        ...prev,
        ...data.results,
      }))
      // Re-hide metrics on the reprocessed card so user confirms the new prediction
      setConfirmed((prev) => ({ ...prev, [modelKey]: false }))
    } catch (err) {
      if (err.status === 429 && err.data?.capped) {
        setCapped(true)
        setAttempt(err.data.attempts_used ?? maxAttempts)
      } else {
        setError(err.message || 'Reprocessing failed')
      }
    } finally {
      setReprocessingModel(null)
    }
  }

  const allConfirmed = Boolean(results && confirmed.standard && confirmed.dynamic && confirmed.skdr)

  const comparisonData = useMemo(() => {
    if (!results) return []
    return [
      {
        name: 'Standard',
        mflops: results.standard.metrics.executed_mflops,
        savedPct: results.standard.metrics.flops_saved_pct,
        blocks: results.standard.metrics.blocks_executed,
        latencyMs: results.standard.metrics.gpu_latency_ms,
        color: '#94a3b8',
      },
      {
        name: 'Dynamic',
        mflops: results.dynamic.metrics.executed_mflops,
        savedPct: results.dynamic.metrics.flops_saved_pct,
        blocks: results.dynamic.metrics.blocks_executed,
        latencyMs: results.dynamic.metrics.gpu_latency_ms,
        color: '#22d3ee',
      },
      {
        name: 'SKDR-ViT',
        mflops: results.skdr.metrics.executed_mflops,
        savedPct: results.skdr.metrics.flops_saved_pct,
        blocks: results.skdr.metrics.blocks_executed,
        latencyMs: results.skdr.metrics.gpu_latency_ms,
        color: '#34d399',
      },
    ]
  }, [results])

  return (
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8 space-y-8">
      {/* Control Header */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <Link
            to="/"
            className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-400 hover:text-emerald-400 transition-colors mb-2"
          >
            <ArrowLeft className="h-3.5 w-3.5" /> Back to Research Overview
          </Link>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-white tracking-tight flex items-center gap-2.5">
            <Sparkles className="h-6 w-6 text-emerald-400" />
            Live GPU Side-by-Side Comparison
          </h1>
          <p className="text-xs sm:text-sm text-slate-400 mt-1">
            Upload any image to compare <strong className="text-slate-200">Standard</strong>,{' '}
            <strong className="text-cyan-300">Dynamic</strong>, and{' '}
            <strong className="text-emerald-300">SKDR-ViT (Our Model)</strong> live on CUDA.
          </p>
          {currentDomainObj?.description && (
            <p className="text-xs text-emerald-300/90 mt-1.5">
              Active model scope: {currentDomainObj.description}
            </p>
          )}
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 lg:w-[540px]">
          <div>
            <label htmlFor="domain-select" className="block text-[11px] font-semibold uppercase tracking-wider text-slate-400 mb-1">
              Dataset / Model Domain
            </label>
            <select
              id="domain-select"
              value={selectedDomain}
              onChange={(e) => handleDomainChange(e.target.value)}
              className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2.5 text-xs font-medium text-white focus:border-emerald-500 focus:outline-none"
            >
              {domains.map((dom) => (
                <option key={dom.key} value={dom.key}>
                  {dom.display_name}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="preset-select" className="block text-[11px] font-semibold uppercase tracking-wider text-slate-400 mb-1">
              SKDR Safety Preset
            </label>
            <select
              id="preset-select"
              value={selectedPreset}
              onChange={(e) => setSelectedPreset(e.target.value)}
              className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2.5 text-xs font-medium text-white focus:border-emerald-500 focus:outline-none"
            >
              {currentDomainObj &&
                Object.entries(currentDomainObj.presets).map(([pname, pcfg]) => (
                  <option key={pname} value={pname}>
                    {pname} [{pcfg.source}]
                  </option>
                ))}
            </select>
          </div>
        </div>
      </div>

      {/* Upload & Preview Panel */}
      <div className="glass-panel rounded-2xl p-5 sm:p-6">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
          <div className="lg:col-span-7">
            <div
              onDragOver={(e) => {
                e.preventDefault()
                setDragActive(true)
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={(e) => {
                e.preventDefault()
                setDragActive(false)
                const dropped = e.dataTransfer.files?.[0]
                if (dropped) acceptNewFile(dropped)
              }}
              onClick={() => fileInputRef.current?.click()}
              className={`rounded-2xl border-2 border-dashed p-7 text-center transition-all cursor-pointer ${
                dragActive
                  ? 'border-emerald-400 bg-emerald-500/10'
                  : 'border-slate-700 bg-slate-900/60 hover:border-emerald-500/60 hover:bg-slate-900/90'
              }`}
            >
              <input
                ref={fileInputRef}
                data-testid="image-upload-input"
                type="file"
                accept=".jpg,.jpeg,.png,.webp,.bmp,image/jpeg,image/png,image/webp,image/bmp"
                className="hidden"
                onChange={(e) => {
                  const chosen = e.target.files?.[0]
                  if (chosen) acceptNewFile(chosen)
                  e.target.value = ''
                }}
              />
              <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 mb-3">
                <Upload className="h-6 w-6" />
              </div>
              <p className="text-sm font-semibold text-white">
                Drop an image here or click to browse
              </p>
              <p className="text-xs text-slate-400 mt-1">
                Supports JPG, PNG, WEBP, BMP (up to 10 MB) • Auto-runs on{' '}
                {health?.gpu_name || 'CUDA GPU'}
              </p>
            </div>

            {samples.length > 0 && (
              <div className="mt-4">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 mb-2">
                  Quick Sample Images ({selectedDomain})
                </div>
                <div className="flex flex-wrap gap-2">
                  {samples.map((s) => (
                    <button
                      key={s.filename}
                      type="button"
                      onClick={() => handleSampleClick(s)}
                      className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-200 hover:border-emerald-500/60 hover:text-emerald-300 transition-colors cursor-pointer"
                    >
                      {s.label}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Preview & Trigger Column */}
          <div className="lg:col-span-5 flex flex-col sm:flex-row lg:flex-col items-center gap-4">
            {previewUrl ? (
              <div className="w-full rounded-xl border border-slate-800 bg-slate-900/90 p-3 flex items-center gap-4">
                <img
                  src={previewUrl}
                  alt="Uploaded preview"
                  className="h-24 w-24 rounded-lg object-cover border border-slate-700 shrink-0"
                />
                <div className="min-w-0 flex-1 space-y-1">
                  <div className="text-xs font-semibold text-white truncate">{file?.name}</div>
                  {imgDimensions && (
                    <div className="text-[11px] font-mono text-slate-400">
                      {imgDimensions.width} × {imgDimensions.height} px → 224 × 224 ViT
                    </div>
                  )}
                  <div className="text-[11px] text-emerald-400 font-mono flex items-center gap-1">
                    <Cpu className="h-3 w-3" /> {currentDomainObj?.num_classes || '—'} classes loaded
                  </div>
                </div>
              </div>
            ) : (
              <div className="w-full rounded-xl border border-slate-800 bg-slate-900/50 p-6 text-center text-xs text-slate-500 flex flex-col items-center gap-2">
                <ImageIcon className="h-7 w-7 text-slate-600" />
                <span>No image uploaded yet</span>
              </div>
            )}

            <button
              type="button"
              disabled={!file || loading}
              onClick={() => runInitialPrediction(file, selectedDomain, selectedPreset)}
              className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-emerald-500 px-5 py-3 text-sm font-bold text-slate-950 shadow-lg shadow-emerald-500/20 hover:bg-emerald-400 transition-all cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
            >
              {loading ? (
                <>
                  <RefreshCw className="h-4 w-4 animate-spin" /> Running GPU Comparison...
                </>
              ) : (
                <>
                  <Play className="h-4 w-4" /> Run GPU Comparison
                </>
              )}
            </button>
          </div>
        </div>
      </div>

      {/* Error Alert */}
      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200 flex items-center gap-2.5">
          <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
          <span>{error}</span>
        </div>
      )}

      {/* Refinement Mode Badge */}
      {refinementMode && attempt > 0 && (
        <div
          data-testid="refinement-badge"
          className="rounded-xl border border-cyan-500/35 bg-cyan-500/10 px-4 py-2.5 text-xs font-medium text-cyan-200 flex items-center justify-between flex-wrap gap-2"
        >
          <span>{refinementMode}</span>
          <span className="font-mono text-cyan-300">
            Session Attempts Used: {attempt}/{maxAttempts}
          </span>
        </div>
      )}

      {/* Abuse-Prevention Cap Reached Banner (Exact Required Wording) */}
      {capped && (
        <div
          data-testid="cap-warning-banner"
          className="rounded-xl border border-amber-500/50 bg-amber-500/15 px-4 py-3.5 text-sm text-amber-200 flex items-center gap-3"
        >
          <AlertTriangle className="h-5 w-5 shrink-0 text-amber-400" />
          <span>
            Reprocessing limit reached (5/5 attempts) to prevent abuse. You may confirm the current
            prediction or upload a new image.
          </span>
        </div>
      )}

      {/* Loading Skeleton */}
      {loading && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {[0, 1, 2].map((i) => (
            <div key={i} className="glass-panel rounded-2xl p-5 space-y-4 animate-pulse">
              <div className="h-6 w-1/2 rounded bg-slate-800" />
              <div className="h-24 w-full rounded-xl bg-slate-800/80" />
              <div className="space-y-2">
                <div className="h-3 w-full rounded bg-slate-800" />
                <div className="h-3 w-4/5 rounded bg-slate-800" />
              </div>
              <div className="grid grid-cols-2 gap-2 pt-2">
                <div className="h-10 rounded-xl bg-slate-800" />
                <div className="h-10 rounded-xl bg-slate-800" />
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Three Comparison Result Cards */}
      {!loading && results && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 items-start">
          {['standard', 'dynamic', 'skdr'].map((key) => (
            <ResultCard
              key={key}
              modelKey={key}
              result={results[key]}
              isMedical={Boolean(currentDomainObj?.is_medical)}
              confirmed={confirmed[key]}
              reprocessingThis={reprocessingModel === key}
              anyReprocessing={Boolean(reprocessingModel)}
              attemptsUsed={attempt}
              maxAttempts={maxAttempts}
              capped={capped}
              cumulativeMflops={cumulativeMflops[key] || 0}
              onConfirmYes={handleConfirmYes}
              onReprocessNo={handleReprocessNo}
            />
          ))}
        </div>
      )}

      {/* Head-to-Head Image Comparison Strip (Revealed Once ALL 3 Cards Are Confirmed) */}
      {allConfirmed && (
        <div
          data-testid="head-to-head-summary"
          className="glass-panel rounded-2xl p-6 border border-emerald-500/35 space-y-6"
        >
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <h2 className="text-lg font-bold text-white flex items-center gap-2">
                <BarChart3 className="h-5 w-5 text-emerald-400" />
                Head-to-Head Image Efficiency Summary
              </h2>
              <p className="text-xs text-slate-400">
                Direct compute, block allocation, and CUDA latency comparison for this uploaded image.
              </p>
            </div>
            <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-mono text-emerald-300">
              All 3 Predictions Confirmed ✓
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="rounded-xl bg-slate-900/70 border border-slate-800 p-4">
              <div className="text-xs font-semibold text-slate-300 mb-3">
                Executed Compute (MFLOPs — Lower is Better)
              </div>
              <div className="h-52">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={comparisonData} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                    <XAxis dataKey="name" tick={{ fill: '#cbd5e1', fontSize: 12 }} />
                    <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: '8px', fontSize: '12px' }}
                      formatter={(val) => [`${val} MFLOPs`, 'Executed']}
                    />
                    <Bar dataKey="mflops" radius={[6, 6, 0, 0]}>
                      {comparisonData.map((d, i) => (
                        <Cell key={i} fill={d.color} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-xl bg-slate-900/70 border border-slate-800 p-4">
              <div className="text-xs font-semibold text-slate-300 mb-3">
                FLOPs Saved (%) &amp; Executed Blocks
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs font-mono">
                  <thead className="text-slate-400 border-b border-slate-800">
                    <tr>
                      <th className="py-2 pr-3 font-sans">Model</th>
                      <th className="py-2 pr-3">Blocks</th>
                      <th className="py-2 pr-3">MFLOPs</th>
                      <th className="py-2 pr-3">Saved %</th>
                      <th className="py-2">GPU ms</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {comparisonData.map((row) => (
                      <tr key={row.name}>
                        <td className="py-3 pr-3 font-sans font-semibold text-white">{row.name}</td>
                        <td className="py-3 pr-3 text-slate-300">{row.blocks}/12</td>
                        <td className="py-3 pr-3 text-slate-300">{row.mflops.toFixed(2)}</td>
                        <td className="py-3 pr-3 font-bold text-emerald-300">{row.savedPct.toFixed(2)}%</td>
                        <td className="py-3 text-slate-300">{row.latencyMs.toFixed(2)} ms</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

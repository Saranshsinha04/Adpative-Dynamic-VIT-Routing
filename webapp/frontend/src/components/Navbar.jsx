import { Link, useLocation } from 'react-router-dom'
import { Cpu, Sparkles, ArrowRight, Activity } from 'lucide-react'

export default function Navbar({ health }) {
  const location = useLocation()
  const isPredict = location.pathname === '/predict'

  return (
    <header className="sticky top-0 z-50 border-b border-slate-800/80 bg-slate-950/85 backdrop-blur-md">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3.5 sm:px-6 lg:px-8">
        <Link to="/" className="flex items-center gap-2.5 group">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-emerald-500 to-cyan-500 text-slate-950 shadow-lg shadow-emerald-500/20">
            <Sparkles className="h-5 w-5" />
          </div>
          <div>
            <span className="text-base font-bold tracking-tight text-white">SKDR-ViT</span>
            <span className="hidden sm:block text-[11px] font-medium text-slate-400">
              Adaptive Vision Transformer Routing
            </span>
          </div>
        </Link>

        <nav className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-300">
          {!isPredict ? (
            <>
              <a href="#overview" className="hover:text-emerald-400 transition-colors">
                Overview
              </a>
              <a href="#how" className="hover:text-emerald-400 transition-colors">
                How It Works
              </a>
              <a href="#benchmarks" className="hover:text-emerald-400 transition-colors">
                Benchmarks
              </a>
            </>
          ) : (
            <Link to="/" className="hover:text-emerald-400 transition-colors">
              Research Overview
            </Link>
          )}
          <Link
            to="/predict"
            className={`transition-colors ${
              isPredict ? 'text-emerald-400 font-semibold' : 'hover:text-emerald-400'
            }`}
          >
            Live Demo
          </Link>
        </nav>

        <div className="flex items-center gap-3">
          <div
            className={`hidden sm:flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium ${
              health?.cuda_available
                ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                : 'border-amber-500/30 bg-amber-500/10 text-amber-300'
            }`}
            title={
              health
                ? `VRAM: ${health.vram_allocated_mb} / ${health.vram_total_mb} MB | Domains: ${(health.loaded_domains || []).join(', ')}`
                : 'Connecting to backend...'
            }
          >
            {health?.cuda_available ? (
              <span className="relative flex h-2 w-2">
                <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-75" />
                <span className="relative inline-flex h-2 w-2 rounded-full bg-emerald-400" />
              </span>
            ) : (
              <Activity className="h-3.5 w-3.5 animate-pulse" />
            )}
            <Cpu className="h-3.5 w-3.5" />
            <span className="max-w-[190px] truncate">
              {health?.cuda_available
                ? `CUDA: ${health.gpu_name.replace('NVIDIA GeForce ', '')}`
                : health
                ? `Device: ${health.device}`
                : 'Connecting GPU...'}
            </span>
          </div>

          {!isPredict && (
            <Link
              to="/predict"
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500 px-3.5 py-2 text-xs font-semibold text-slate-950 shadow-md shadow-emerald-500/20 hover:bg-emerald-400 transition-colors"
            >
              Try It Out
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          )}
        </div>
      </div>
    </header>
  )
}

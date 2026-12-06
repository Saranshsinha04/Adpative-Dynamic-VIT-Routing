import { useEffect, useState } from 'react'
import { Route, Routes } from 'react-router-dom'
import Navbar from './components/Navbar.jsx'
import Home from './pages/Home.jsx'
import Predict from './pages/Predict.jsx'
import { fetchHealth, fetchResearchMetrics } from './api.js'

export default function App() {
  const [health, setHealth] = useState(null)
  const [research, setResearch] = useState(null)
  const [researchError, setResearchError] = useState(null)

  useEffect(() => {
    let active = true
    fetchHealth()
      .then((data) => {
        if (active) setHealth(data)
      })
      .catch(() => {})

    fetchResearchMetrics()
      .then((data) => {
        if (active) setResearch(data)
      })
      .catch((err) => {
        if (active) setResearchError(err.message || 'Failed to load benchmark CSVs')
      })

    return () => {
      active = false
    }
  }, [])

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      <Navbar health={health} />
      <main className="flex-1">
        <Routes>
          <Route
            path="/"
            element={<Home health={health} research={research} researchError={researchError} />}
          />
          <Route path="/predict" element={<Predict health={health} />} />
        </Routes>
      </main>
    </div>
  )
}

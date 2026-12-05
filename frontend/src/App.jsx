import { useEffect, useMemo, useState } from 'react'
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import './styles.css'

const API = '/api'
const ACTIVATIONS = ['relu', 'tanh', 'sigmoid', 'linear']
const DEFAULT_CONFIG = {
  dataset: 'xor',
  hidden_layers: [{ neurons: 4, activation: 'tanh' }],
  learning_rate: 0.8,
  epochs: 1200,
  batch_size: 4,
  seed: 7,
}

const DATASET_COPY = {
  and: 'Learn a simple logical rule.',
  or: 'Learn when either input is active.',
  xor: 'Learn a pattern a straight line cannot solve.',
  circle: 'Separate points by distance from the centre.',
  spiral: 'Untangle two winding classes.',
  linear: 'Fit a line through noisy observations.',
}

const pretty = (value, digits = 4) => {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—'
  return Number(value).toFixed(digits)
}

const titleCase = (value = '') => value.charAt(0).toUpperCase() + value.slice(1)

async function request(path, options = {}) {
  const response = await fetch(`${API}${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  })
  const body = await response.json()
  if (!response.ok) {
    const detail = Array.isArray(body.detail)
      ? body.detail.map((item) => `${(item.loc || []).join('.')}: ${item.msg}`).join('; ')
      : body.detail
    throw new Error(detail || 'The backend returned an error.')
  }
  return body
}

function Logo() {
  return (
    <a className="logo" href="#top" aria-label="NeuralLab home">
      <span className="logo-mark" aria-hidden="true"><i /><i /><i /></span>
      <span>Neural<span>Lab</span></span>
    </a>
  )
}

function ThemeToggle({ theme, onToggle }) {
  return <button className="theme-toggle" type="button" onClick={onToggle} aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}><span className="theme-icon">{theme === 'dark' ? '○' : '●'}</span>{theme === 'dark' ? 'Light' : 'Dark'}</button>
}

function DatasetPreview({ info, selectedIndex, onSample }) {
  if (!info) return null
  const points = info.preview || []
  const isRegression = info.task === 'regression'
  const xValues = points.map((point) => point.input[0])
  const yValues = isRegression ? points.map((point) => point.output) : points.map((point) => point.input[1] ?? 0)
  const xMin = Math.min(...xValues, 0)
  const xMax = Math.max(...xValues, 1)
  const yMin = Math.min(...yValues, 0)
  const yMax = Math.max(...yValues, 1)
  const px = (value) => 13 + ((value - xMin) / Math.max(0.0001, xMax - xMin)) * 164
  const py = (value) => 82 - ((value - yMin) / Math.max(0.0001, yMax - yMin)) * 65
  return (
    <svg className="dataset-mini-plot" viewBox="0 0 190 96" role="img" aria-label={`${info.label} preview`}>
      <line x1="13" y1="82" x2="177" y2="82" className="plot-axis" />
      <line x1="13" y1="14" x2="13" y2="82" className="plot-axis" />
      {points.map((point, index) => <circle key={`${index}-${point.output}`} cx={px(point.input[0])} cy={py(isRegression ? point.output : (point.input[1] ?? 0))} r={selectedIndex === index ? 4 : 2.4} className={point.output > 0.5 ? 'plot-point positive' : 'plot-point'} onClick={(event) => { event.stopPropagation(); onSample(index) }} />)}
    </svg>
  )
}

function DatasetCard({ info, active, disabled, onSelect, onSample, selectedIndex }) {
  return (
    <button className={`dataset-card ${active ? 'selected' : ''}`} type="button" disabled={disabled} onClick={() => onSelect(info.name)}>
      <span className="dataset-card-top"><span className="dataset-name">{info.name === 'linear' ? 'Linear regression' : info.label.replace(' gate', '')}</span><span className="dataset-arrow">↗</span></span>
      <span className="dataset-copy">{DATASET_COPY[info.name]}</span>
      <DatasetPreview info={info} selectedIndex={selectedIndex} onSample={onSample} />
    </button>
  )
}

function ArchitectureEditor({ config, inputSize, disabled, updateLayer, addLayer, removeLayer }) {
  return (
    <div className="advanced-block">
      <div className="field-heading">Network architecture <span>{config.hidden_layers.length}/5 hidden layers</span></div>
      <div className="architecture-list">
        <div className="architecture-row fixed"><span className="architecture-label">Input</span><b>{inputSize ?? '—'} features</b></div>
        {config.hidden_layers.map((layer, index) => <div className="architecture-row" key={index}><label>Hidden {index + 1}<input type="number" min="1" max="12" value={layer.neurons} disabled={disabled} onChange={(event) => updateLayer(index, 'neurons', Math.min(12, Math.max(1, Number(event.target.value) || 1)))} /></label><label>Activation<select value={layer.activation} disabled={disabled} onChange={(event) => updateLayer(index, 'activation', event.target.value)}>{ACTIVATIONS.map((name) => <option key={name} value={name}>{name}</option>)}</select></label><button className="remove-layer" type="button" disabled={disabled} onClick={() => removeLayer(index)} aria-label={`Remove hidden layer ${index + 1}`}>×</button></div>)}
        <div className="architecture-row fixed"><span className="architecture-label">Output</span><b>{inputSize === 1 ? 'linear / MSE' : 'sigmoid / BCE'}</b></div>
      </div>
      <button className="text-button" type="button" disabled={disabled || config.hidden_layers.length >= 5} onClick={addLayer}>+ Add hidden layer</button>
      <p className="field-note">Hidden layers support 1–12 neurons. The output layer follows the selected problem.</p>
    </div>
  )
}

function NetworkView({ snapshot, onNode, onWeight, selected }) {
  const network = snapshot?.network
  if (!network) return <div className="network-empty">Loading the model snapshot…</div>
  const width = 900
  const height = 430
  const layerGap = width / (network.layer_sizes.length + 1)
  const positions = network.layer_sizes.map((size, layerIndex) => Array.from({ length: size }, (_, index) => ({
    x: layerGap * (layerIndex + 1),
    y: size === 1 ? height / 2 : 42 + (index / (size - 1)) * (height - 84),
  })))
  const edges = network.weights.flatMap((matrix, layerIndex) => matrix.flatMap((row, dest) => row.map((weight, source) => {
    const start = positions[layerIndex][source]
    const end = positions[layerIndex + 1][dest]
    const isSelected = selected?.type === 'weight' && selected.layer === layerIndex && selected.source === source && selected.dest === dest
    const isNegative = weight < 0
    return <line key={`${layerIndex}-${dest}-${source}`} x1={start.x} y1={start.y} x2={end.x} y2={end.y} className={`network-edge ${isNegative ? 'negative' : 'positive'} ${isSelected ? 'selected' : ''}`} strokeOpacity={isSelected ? 1 : Math.min(0.82, 0.18 + Math.abs(weight) * 0.5)} strokeWidth={isSelected ? 4 : Math.max(1, Math.min(3.5, Math.abs(weight) * 1.25))} strokeDasharray={isNegative ? '7 5' : undefined} onClick={() => onWeight(layerIndex, source, dest)} />
  })))
  return (
    <div className="network-view">
      <svg viewBox={`0 0 ${width} ${height}`} className="network-svg" role="img" aria-label="Interactive neural network diagram">
        {edges}
        {positions.map((layer, layerIndex) => layer.map((position, index) => {
          const value = network.activations[layerIndex]?.[index] ?? 0
          const isSelected = selected?.type === 'node' && selected.layer === layerIndex && selected.index === index
          const intensity = Math.max(0.08, Math.min(0.92, Math.abs(value)))
          return <g key={`${layerIndex}-${index}`} className="node-group" onClick={() => onNode(layerIndex, index)}><circle cx={position.x} cy={position.y} r={isSelected ? 22 : 18} className={`network-node ${isSelected ? 'selected' : ''}`} style={{ '--node-intensity': intensity }} /><text x={position.x} y={position.y + 4} textAnchor="middle" className="node-value">{pretty(value, 2)}</text>{index === 0 && <text x={position.x} y={height - 12} textAnchor="middle" className="layer-label">{layerIndex === 0 ? 'INPUT' : layerIndex === positions.length - 1 ? 'OUTPUT' : `HIDDEN ${layerIndex}`}</text>}</g>
        }))}
      </svg>
      <div className="diagram-caption"><span><i className="legend-solid" />positive weight</span><span><i className="legend-dashed" />negative weight</span><span>Line thickness = magnitude</span><span className="caption-action">Select a node or connection to explore it</span></div>
    </div>
  )
}

function Inspector({ snapshot, selected, onClear }) {
  const network = snapshot?.network
  if (!network || !selected) return null
  if (selected.type === 'node') {
    const activation = network.activations[selected.layer]?.[selected.index]
    const isInput = selected.layer === 0
    const bias = isInput ? null : network.biases[selected.layer - 1]?.[selected.index]
    const incoming = isInput ? [] : network.weights[selected.layer - 1]?.[selected.index] || []
    return <aside className="inspector-drawer" aria-label="Neuron inspector"><InspectorHeader title={`${selected.layer === 0 ? 'Input' : selected.layer === network.layer_sizes.length - 1 ? 'Output' : `Hidden ${selected.layer}`} neuron ${selected.index + 1}`} onClear={onClear} /><div className="inspector-lead"><span>Activation</span><strong>{pretty(activation, 6)}</strong><small>{isInput ? 'The selected sample feature.' : 'The value produced during the forward pass.'}</small></div><div className="inspector-grid"><Readout label="Layer" value={selected.layer} /><Readout label="Bias" value={bias === null ? '—' : pretty(bias, 6)} /><Readout label="Function" value={network.activation_functions[selected.layer]} /></div>{!isInput && <div className="incoming-weights"><h4>Incoming weights</h4>{incoming.map((weight, index) => <div className="weight-line" key={index}><span>From neuron {index + 1}</span><b>{pretty(weight, 5)}</b></div>)}</div>}<p className="inspector-note">These values come directly from the latest backend snapshot.</p></aside>
  }
  const update = network.updates[selected.layer]
  const before = update?.before?.[selected.dest]?.[selected.source]
  const after = update?.after?.[selected.dest]?.[selected.source]
  const gradient = update?.gradient?.[selected.dest]?.[selected.source]
  const sourceLayer = selected.layer === 0 ? 'Input' : `Hidden ${selected.layer}`
  const destLayer = selected.layer + 1 === network.layer_sizes.length - 1 ? 'Output' : `Hidden ${selected.layer + 1}`
  return <aside className="inspector-drawer" aria-label="Connection inspector"><InspectorHeader title={`${sourceLayer} ${selected.source + 1} → ${destLayer} ${selected.dest + 1}`} onClear={onClear} /><div className="inspector-lead"><span>Current weight</span><strong>{pretty(after, 7)}</strong><small>How strongly the source neuron influences the destination.</small></div><div className="inspector-grid two"><Readout label="Before update" value={pretty(before, 7)} /><Readout label="Gradient" value={pretty(gradient, 7)} /><Readout label="After update" value={pretty(after, 7)} /><Readout label="Learning rate" value={pretty(snapshot.config.learning_rate, 5)} /></div><p className="inspector-note">Before and after refer to the most recent optimizer step. Values are emitted by the NumPy engine.</p></aside>
}

function InspectorHeader({ title, onClear }) {
  return <div className="inspector-header"><div><span className="eyebrow">Selected element</span><h3>{title}</h3></div><button className="close-button" type="button" onClick={onClear} aria-label="Close inspector">×</button></div>
}

function Readout({ label, value }) {
  return <div className="readout"><span>{label}</span><b>{value}</b></div>
}

function LossPanel({ history }) {
  return <section className="loss-section"><div className="section-title-row"><div><span className="eyebrow">Training history</span><h2>Loss over time</h2></div><span className="section-meta">Actual backend history</span></div><div className="chart-wrap">{history?.length ? <ResponsiveContainer width="100%" height="100%"><LineChart data={history} margin={{ top: 14, right: 16, left: 0, bottom: 0 }}><CartesianGrid stroke="currentColor" opacity={0.14} strokeDasharray="2 5" vertical={false} /><XAxis dataKey="epoch" tick={{ fill: 'currentColor', fontSize: 10 }} tickLine={false} axisLine={false} /><YAxis tick={{ fill: 'currentColor', fontSize: 10 }} tickLine={false} axisLine={false} width={42} domain={['auto', 'auto']} /><Tooltip contentStyle={{ background: 'var(--panel)', border: '1px solid var(--border)', color: 'var(--text)', borderRadius: 6, fontFamily: 'IBM Plex Mono' }} labelStyle={{ color: 'var(--text)' }} formatter={(value) => [Number(value).toFixed(6), 'loss']} /><Line type="monotone" dataKey="loss" stroke="currentColor" strokeWidth={2} dot={false} isAnimationActive={false} /></LineChart></ResponsiveContainer> : <div className="chart-empty"><span>—</span><p>Train the network to see its loss curve.</p></div>}</div></section>
}

function TrainingBar({ snapshot, training, onTrain, onReset }) {
  const status = training ? 'Training' : snapshot?.status?.epoch >= snapshot?.status?.total_epochs && snapshot?.status?.epoch > 0 ? 'Completed' : 'Ready'
  const progress = Math.round((snapshot?.status?.progress || 0) * 100)
  return <section className="training-bar"><div className="training-main"><div className={`status-dot ${training ? 'running' : ''}`} /><div><span className="eyebrow">Training status</span><strong>{status}</strong><small>{training ? 'The model is updating in the background.' : 'Start with the default XOR experiment.'}</small></div></div><div className="training-stats"><div><span>Epoch</span><b>{snapshot?.status?.epoch ?? 0}<small>/{snapshot?.status?.total_epochs ?? 0}</small></b></div><div><span>Loss</span><b>{pretty(snapshot?.status?.loss, 6)}</b></div><div className="progress-stat"><span>Progress</span><div className="progress-line"><i style={{ width: `${progress}%` }} /></div><b>{progress}%</b></div></div><div className="training-actions"><button className="primary-button" type="button" disabled={training} onClick={onTrain}>{training ? 'Training…' : status === 'Completed' ? 'Train again' : 'Train network'}</button><button className="secondary-button" type="button" disabled={training} onClick={onReset}>Reset</button></div></section>
}

function App() {
  const [datasets, setDatasets] = useState([])
  const [config, setConfig] = useState(DEFAULT_CONFIG)
  const [snapshot, setSnapshot] = useState(null)
  const [selected, setSelected] = useState(null)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [syncing, setSyncing] = useState(false)
  const [diagnostic, setDiagnostic] = useState(null)
  const [advancedOpen, setAdvancedOpen] = useState(false)
  const [theme, setTheme] = useState('dark')
  const info = useMemo(() => datasets.find((dataset) => dataset.name === config.dataset) || snapshot?.dataset, [datasets, config.dataset, snapshot])
  const training = Boolean(snapshot?.status?.training)

  useEffect(() => {
    let alive = true
    request('/datasets').then((data) => alive && setDatasets(data)).catch((err) => alive && setError(err.message))
    request('/session').then((data) => alive && setSnapshot(data)).catch((err) => alive && setError(err.message))
    return () => { alive = false }
  }, [])

  useEffect(() => {
    if (!snapshot?.status?.training) return undefined
    const interval = setInterval(() => request('/session').then(setSnapshot).catch((err) => setError(err.message)), 420)
    return () => clearInterval(interval)
  }, [snapshot?.status?.training])

  useEffect(() => {
    if (!snapshot || training) return undefined
    const timer = setTimeout(async () => {
      setSyncing(true)
      try {
        const data = await request('/session', { method: 'POST', body: JSON.stringify(config) })
        setSnapshot(data)
        setSelected(null)
        setNotice('Model updated from the current configuration.')
        setError('')
      } catch (err) {
        setError(err.message)
      } finally {
        setSyncing(false)
      }
    }, 380)
    return () => clearTimeout(timer)
  }, [config.dataset, JSON.stringify(config.hidden_layers), config.learning_rate, config.epochs, config.batch_size, config.seed])

  const updateConfig = (field, value) => setConfig((current) => ({ ...current, [field]: value }))
  const updateLayer = (index, field, value) => setConfig((current) => ({ ...current, hidden_layers: current.hidden_layers.map((layer, layerIndex) => layerIndex === index ? { ...layer, [field]: value } : layer) }))
  const addLayer = () => setConfig((current) => ({ ...current, hidden_layers: [...current.hidden_layers, { neurons: 4, activation: 'tanh' }] }))
  const removeLayer = (index) => setConfig((current) => ({ ...current, hidden_layers: current.hidden_layers.filter((_, layerIndex) => layerIndex !== index) }))

  const startTraining = async () => {
    setError('')
    setNotice('')
    try {
      await request('/session/train', { method: 'POST' })
      setSnapshot(await request('/session'))
      setSelected(null)
    } catch (err) { setError(err.message) }
  }
  const resetModel = async () => {
    try {
      setSnapshot(await request('/session/reset', { method: 'POST' }))
      setSelected(null)
      setNotice('Model reset with the configured random seed.')
      setError('')
    } catch (err) { setError(err.message) }
  }
  const chooseSample = async (index) => {
    try { setSnapshot(await request('/session/sample', { method: 'POST', body: JSON.stringify({ index }) })); setSelected({ type: 'node', layer: 0, index: 0 }) } catch (err) { setError(err.message) }
  }
  const runDiagnostic = async () => {
    try { setDiagnostic(await request('/diagnostics/gradient-check')); setError('') } catch (err) { setError(err.message) }
  }

  return <div className={`app-shell theme-${theme}`} id="top">
    <header className="top-nav"><Logo /><nav aria-label="Main navigation"><a className="active" href="#playground">Playground</a><ThemeToggle theme={theme} onToggle={() => setTheme((current) => current === 'dark' ? 'light' : 'dark')} /></nav></header>
    <main id="playground" className="page-shell">
      <section className="intro"><span className="eyebrow">Interactive neural network playground</span><h1>Understand how neural networks learn.</h1><p>Build a neural network, train it on real data, and watch how its connections and predictions change.</p></section>
      <section className="problem-section"><div className="section-title-row"><div><span className="eyebrow">01 / Choose a problem</span><h2>Start with a question.</h2></div><span className="section-meta">{info?.task === 'regression' ? 'Prediction' : 'Classification'} · {info?.samples || '—'} examples</span></div><div className="dataset-grid">{datasets.map((dataset) => <DatasetCard key={dataset.name} info={dataset} active={dataset.name === config.dataset} disabled={training} onSelect={(name) => updateConfig('dataset', name)} onSample={chooseSample} selectedIndex={snapshot?.dataset?.selected_index ?? 0} />)}</div></section>
      <section className="workspace-section"><div className="section-title-row workspace-heading"><div><span className="eyebrow">02 / Explore the model</span><h2>Your neural network</h2></div><span className="section-meta">{syncing ? 'Updating model…' : 'Click any part of the diagram to inspect it'}</span></div><div className="network-panel"><NetworkView snapshot={snapshot} selected={selected} onNode={(layer, index) => setSelected({ type: 'node', layer, index })} onWeight={(layer, source, dest) => setSelected({ type: 'weight', layer, source, dest })} /></div><Inspector snapshot={snapshot} selected={selected} onClear={() => setSelected(null)} /><TrainingBar snapshot={snapshot} training={training} onTrain={startTraining} onReset={resetModel} /></section>
      <LossPanel history={snapshot?.history || []} />
      <section className="advanced-section"><button className="advanced-toggle" type="button" aria-expanded={advancedOpen} onClick={() => setAdvancedOpen((open) => !open)}><span><span className="eyebrow">03 / Optional</span><strong>Advanced configuration</strong><small>Change the architecture, training settings, or run a gradient check.</small></span><b>{advancedOpen ? '−' : '+'}</b></button>{advancedOpen && <div className="advanced-content"><ArchitectureEditor config={config} inputSize={info?.features} disabled={training} updateLayer={updateLayer} addLayer={addLayer} removeLayer={removeLayer} /><div className="advanced-settings"><div className="field-heading">Training settings <span>Applied to the next run</span></div><div className="settings-grid"><label>Learning rate<input type="number" min="0.001" max="10" step="0.05" value={config.learning_rate} disabled={training} onChange={(event) => updateConfig('learning_rate', Number(event.target.value))} /></label><label>Epochs<input type="number" min="1" max="10000" step="100" value={config.epochs} disabled={training} onChange={(event) => updateConfig('epochs', Number(event.target.value))} /></label><label>Batch size<input type="number" min="1" max="256" step="1" value={config.batch_size} disabled={training} onChange={(event) => updateConfig('batch_size', Number(event.target.value))} /></label><label>Random seed<input type="number" min="0" max="2147483647" step="1" value={config.seed} disabled={training} onChange={(event) => updateConfig('seed', Number(event.target.value))} /></label></div></div><div className="diagnostic-panel"><div><div className="field-heading">Gradient check <span>Numerical verification</span></div><p>Compare backpropagation gradients with finite differences on a small test network.</p></div><button className="secondary-button" type="button" onClick={runDiagnostic}>Run check</button>{diagnostic && <strong className={diagnostic.passed ? 'diagnostic-pass' : 'diagnostic-fail'}>{diagnostic.passed ? 'Passed' : 'Review'} · {Number(diagnostic.relative_error).toExponential(2)} relative error</strong>}</div></div>}</section>
      {(error || notice) && <div className={`message ${error ? 'error' : 'notice'}`} role="status"><strong>{error ? 'Something needs attention' : 'Updated'}</strong><span>{error || notice}</span><button type="button" onClick={() => { setError(''); setNotice('') }} aria-label="Dismiss message">×</button></div>}
    </main>
    <footer className="site-footer"><Logo /><span>Real values. Real training. No black box.</span></footer>
  </div>
}

export default App

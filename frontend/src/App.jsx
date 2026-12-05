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

const pretty = (value, digits = 4) => {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—'
  return Number(value).toFixed(digits)
}

const titleCase = (value) => value.charAt(0).toUpperCase() + value.slice(1)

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

function Mark() {
  return (
    <div className="brand-mark" aria-label="NeuralLab">
      <div className="mark-glyph"><span /><span /><span /></div>
      <div><strong>Neural<span>Lab</span></strong><small>transparent learning systems</small></div>
    </div>
  )
}

function StatusPill({ training }) {
  return <span className={`status-pill ${training ? 'live' : ''}`}><i />{training ? 'TRAINING' : 'READY'}</span>
}

function DatasetPreview({ info, onSample, selectedIndex }) {
  if (!info) return null
  const points = info.preview || []
  const isRegression = info.task === 'regression'
  const xValues = points.map((point) => point.input[0])
  const yValues = isRegression ? points.map((point) => point.output) : points.map((point) => point.input[1] ?? 0)
  const xMin = Math.min(...xValues, 0)
  const xMax = Math.max(...xValues, 1)
  const yMin = Math.min(...yValues, 0)
  const yMax = Math.max(...yValues, 1)
  const px = (value) => 18 + ((value - xMin) / Math.max(0.0001, xMax - xMin)) * 190
  const py = (value) => 112 - ((value - yMin) / Math.max(0.0001, yMax - yMin)) * 90
  return (
    <div className="dataset-preview">
      <div className="preview-header"><span>Sample preview</span><span>{info.samples} rows</span></div>
      <svg className="preview-plot" viewBox="0 0 226 130" role="img" aria-label={`${info.label} preview`}>
        <line x1="18" y1="112" x2="208" y2="112" className="plot-axis" />
        <line x1="18" y1="18" x2="18" y2="112" className="plot-axis" />
        {points.map((point, index) => (
          <circle
            key={`${index}-${point.output}`}
            cx={px(point.input[0])}
            cy={py(isRegression ? point.output : (point.input[1] ?? 0))}
            r={selectedIndex === index ? 5 : 3.6}
            className={selectedIndex === index ? 'plot-dot selected' : `plot-dot ${point.output > 0.5 ? 'positive' : 'negative'}`}
            onClick={() => onSample(index)}
          />
        ))}
        <text x="21" y="126" className="plot-label">feature 01</text>
        <text x="155" y="14" className="plot-label">{isRegression ? 'target' : 'feature 02'}</text>
      </svg>
      <div className="preview-stats">
        <span><small>INPUTS</small>{info.features}</span>
        <span><small>OUTPUT</small>{info.outputs}</span>
        <span><small>RANGE</small>{pretty(info.input_range?.[0], 2)} → {pretty(info.input_range?.[1], 2)}</span>
      </div>
    </div>
  )
}

function ArchitectureEditor({ config, inputSize, disabled, updateLayer, addLayer, removeLayer }) {
  return (
    <section className="control-section">
      <div className="section-heading"><span>02 / Architecture</span><em>{config.hidden_layers.length}/5 hidden</em></div>
      <div className="layer-stack">
        <div className="layer-chip fixed"><span className="layer-index">I</span><div><strong>Input layer</strong><small>dataset features</small></div><b>{inputSize ?? '—'} → n</b></div>
        {config.hidden_layers.map((layer, index) => (
          <div className="layer-row" key={index}>
            <span className="layer-index">{String(index + 1).padStart(2, '0')}</span>
            <div className="layer-controls">
              <label>Hidden {index + 1}<input type="number" min="1" max="12" value={layer.neurons} disabled={disabled} onChange={(event) => updateLayer(index, 'neurons', Math.min(12, Math.max(1, Number(event.target.value) || 1)))} /></label>
              <label>Activation<select value={layer.activation} disabled={disabled} onChange={(event) => updateLayer(index, 'activation', event.target.value)}>{ACTIVATIONS.map((name) => <option key={name} value={name}>{name}</option>)}</select></label>
            </div>
            <button className="icon-button" title="Remove hidden layer" disabled={disabled} onClick={() => removeLayer(index)}>×</button>
          </div>
        ))}
        <div className="layer-chip output"><span className="layer-index">O</span><div><strong>Output layer</strong><small>task-aware head</small></div><b>sigmoid / linear</b></div>
      </div>
      <button className="secondary-button add-layer" disabled={disabled || config.hidden_layers.length >= 5} onClick={addLayer}>+ Add hidden layer</button>
      <p className="hint">The output head is selected by the dataset: sigmoid + BCE for classification, linear + MSE for regression.</p>
    </section>
  )
}

function NetworkView({ snapshot, onNode, onWeight, selected }) {
  const network = snapshot?.network
  if (!network) return <div className="empty-instrument">No model snapshot yet.</div>
  const width = 720
  const height = 380
  const layerGap = width / (network.layer_sizes.length + 1)
  const positions = network.layer_sizes.map((size, layerIndex) => Array.from({ length: size }, (_, index) => ({
    x: layerGap * (layerIndex + 1),
    y: size === 1 ? height / 2 : 38 + (index / (size - 1)) * (height - 76),
  })))
  const edgeColor = (value) => value >= 0 ? '#54e5ff' : '#ff6e75'
  const edgeOpacity = (value) => Math.min(0.92, 0.16 + Math.abs(value) * 0.48)
  const edges = network.weights.flatMap((matrix, layerIndex) => matrix.flatMap((row, dest) => row.map((weight, source) => {
    const start = positions[layerIndex][source]
    const end = positions[layerIndex + 1][dest]
    const isSelected = selected?.type === 'weight' && selected.layer === layerIndex && selected.source === source && selected.dest === dest
    return <line key={`${layerIndex}-${dest}-${source}`} x1={start.x} y1={start.y} x2={end.x} y2={end.y} stroke={isSelected ? '#f6c85f' : edgeColor(weight)} strokeOpacity={isSelected ? 1 : edgeOpacity(weight)} strokeWidth={isSelected ? 3.3 : Math.max(0.7, Math.min(3, Math.abs(weight) * 1.1))} className="network-edge" onClick={() => onWeight(layerIndex, source, dest)} />
  })))
  return (
    <div className="network-instrument">
      <svg viewBox={`0 0 ${width} ${height}`} className="network-svg" role="img" aria-label="Interactive neural network visualization">
        <defs>
          <filter id="nodeGlow"><feGaussianBlur stdDeviation="3" result="coloredBlur" /><feMerge><feMergeNode in="coloredBlur" /><feMergeNode in="SourceGraphic" /></feMerge></filter>
        </defs>
        {edges}
        {positions.map((layer, layerIndex) => layer.map((position, index) => {
          const value = network.activations[layerIndex]?.[index] ?? 0
          const isSelected = selected?.type === 'node' && selected.layer === layerIndex && selected.index === index
          const normalized = Math.max(0, Math.min(1, Math.abs(value)))
          return (
            <g key={`${layerIndex}-${index}`} className="node-group" onClick={() => onNode(layerIndex, index)}>
              <circle cx={position.x} cy={position.y} r={isSelected ? 17 : 14} fill={value >= 0 ? `rgba(84,229,255,${0.18 + normalized * 0.6})` : `rgba(255,110,117,${0.18 + normalized * 0.6})`} stroke={isSelected ? '#f6c85f' : value >= 0 ? '#54e5ff' : '#ff6e75'} strokeWidth={isSelected ? 3 : 1.5} filter={isSelected ? 'url(#nodeGlow)' : undefined} />
              <text x={position.x} y={position.y + 4} textAnchor="middle" className="node-value">{pretty(value, 2)}</text>
              {index === 0 && <text x={position.x} y={height - 10} textAnchor="middle" className="layer-label">{layerIndex === 0 ? 'INPUT' : layerIndex === positions.length - 1 ? 'OUTPUT' : `HIDDEN ${layerIndex}`}</text>}
            </g>
          )
        }))}
      </svg>
      <div className="network-legend"><span><i className="legend-positive" />positive weight</span><span><i className="legend-negative" />negative weight</span><span><i className="legend-activation" />node = activation</span><span className="legend-note">click any node or connection</span></div>
    </div>
  )
}

function Inspector({ snapshot, selected, onClear }) {
  const network = snapshot?.network
  if (!network || !selected) return <div className="inspector-empty"><div className="target-crosshair">+</div><strong>Select a network element</strong><span>Click a neuron or connection to inspect values from the latest backend snapshot.</span></div>
  if (selected.type === 'node') {
    const activation = network.activations[selected.layer]?.[selected.index]
    const isInput = selected.layer === 0
    const bias = isInput ? null : network.biases[selected.layer - 1]?.[selected.index]
    const incoming = isInput ? [] : network.weights[selected.layer - 1]?.[selected.index] || []
    return <div className="inspector-content"><div className="inspector-top"><div><span className="eyebrow">Neuron inspector</span><h3>{selected.layer === 0 ? 'Input' : selected.layer === network.layer_sizes.length - 1 ? 'Output' : `Hidden ${selected.layer}`} / N{String(selected.index + 1).padStart(2, '0')}</h3></div><button className="close-button" onClick={onClear}>×</button></div><div className="readout hero-readout"><small>ACTIVATION</small><strong>{pretty(activation, 6)}</strong><span>{isInput ? 'raw sample feature' : 'forward-pass value'}</span></div><div className="readout-grid"><div className="readout"><small>LAYER INDEX</small><strong>{selected.layer}</strong></div><div className="readout"><small>BIAS</small><strong>{bias === null ? '—' : pretty(bias, 6)}</strong></div><div className="readout"><small>FUNCTION</small><strong>{network.activation_functions[selected.layer]}</strong></div></div>{!isInput && <div className="incoming-list"><div className="list-title">Incoming weights <span>{incoming.length}</span></div>{incoming.map((weight, index) => <div className="weight-row" key={index}><span>from N{String(index + 1).padStart(2, '0')}</span><b className={weight >= 0 ? 'positive-text' : 'negative-text'}>{pretty(weight, 5)}</b></div>)}</div>}</div>
  }
  const update = network.updates[selected.layer]
  const before = update?.before?.[selected.dest]?.[selected.source]
  const after = update?.after?.[selected.dest]?.[selected.source]
  const gradient = update?.gradient?.[selected.dest]?.[selected.source]
  const sourceLayer = selected.layer === 0 ? 'Input' : selected.layer === network.layer_sizes.length - 2 ? 'Hidden' : `Hidden ${selected.layer}`
  const destLayer = selected.layer + 1 === network.layer_sizes.length - 1 ? 'Output' : `Hidden ${selected.layer + 1}`
  return <div className="inspector-content"><div className="inspector-top"><div><span className="eyebrow">Weight inspector</span><h3>{sourceLayer} N{String(selected.source + 1).padStart(2, '0')} → {destLayer} N{String(selected.dest + 1).padStart(2, '0')}</h3></div><button className="close-button" onClick={onClear}>×</button></div><div className="update-state"><span>last optimizer update</span><em>before → after</em></div><div className="readout hero-readout"><small>WEIGHT AFTER UPDATE</small><strong className={after >= 0 ? 'positive-text' : 'negative-text'}>{pretty(after, 7)}</strong><span>current connection value</span></div><div className="readout-grid two"><div className="readout"><small>BEFORE</small><strong>{pretty(before, 7)}</strong></div><div className="readout"><small>GRADIENT</small><strong>{pretty(gradient, 7)}</strong></div><div className="readout"><small>LEARNING RATE</small><strong>{pretty(snapshot.config.learning_rate, 5)}</strong></div></div><p className="provenance">These values are emitted by the NumPy engine. Before and after refer to the most recent mini-batch optimizer step.</p></div>
}

function LossPanel({ history }) {
  return <section className="loss-panel"><div className="loss-heading"><div><span className="eyebrow">Training trace</span><h2>Loss over epochs</h2></div><span className="trace-key"><i />backend snapshot</span></div><div className="chart-wrap">{history?.length ? <ResponsiveContainer width="100%" height="100%"><LineChart data={history} margin={{ top: 12, right: 16, left: 0, bottom: 0 }}><CartesianGrid stroke="#263442" strokeDasharray="2 5" vertical={false} /><XAxis dataKey="epoch" tick={{ fill: '#6e8294', fontSize: 10 }} tickLine={false} axisLine={false} /><YAxis tick={{ fill: '#6e8294', fontSize: 10 }} tickLine={false} axisLine={false} width={38} domain={['auto', 'auto']} /><Tooltip contentStyle={{ background: '#111c26', border: '1px solid #2b4150', borderRadius: 4, color: '#eef7fb', fontFamily: 'IBM Plex Mono' }} labelStyle={{ color: '#54e5ff' }} formatter={(value) => [Number(value).toFixed(6), 'loss']} /><Line type="monotone" dataKey="loss" stroke="#54e5ff" strokeWidth={2} dot={false} isAnimationActive={false} /></LineChart></ResponsiveContainer> : <div className="chart-empty"><span>—</span><p>Run training to stream the first loss trace.</p></div>}</div></section>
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
        setNotice('Model reinitialized from the current configuration.')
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

  const currentLoss = snapshot?.status?.loss
  return (
    <div className="app-shell">
      <header className="topbar"><Mark /><div className="topbar-meta"><span className="experiment-id">EXP / {String(config.seed).padStart(4, '0')}</span><StatusPill training={training} /><span className="sync-state">{syncing ? 'syncing model' : 'snapshot-linked'}</span></div></header>
      <main className="workspace">
        <aside className="left-rail">
          <div className="rail-title"><span>Experiment setup</span><small>configure the real model</small></div>
          <section className="control-section"><div className="section-heading"><span>01 / Dataset</span><em>{info?.task || '—'}</em></div><label className="select-label">Training dataset<select value={config.dataset} disabled={training} onChange={(event) => updateConfig('dataset', event.target.value)}>{datasets.map((dataset) => <option key={dataset.name} value={dataset.name}>{dataset.label}</option>)}</select></label>{info && <><p className="dataset-description">{info.task === 'classification' ? 'Binary target · sigmoid head · BCE loss' : 'Continuous target · linear head · MSE loss'}</p><DatasetPreview info={info} selectedIndex={snapshot?.dataset?.selected_index ?? 0} onSample={chooseSample} /></>}</section>
          <ArchitectureEditor config={config} inputSize={info?.features} disabled={training} updateLayer={updateLayer} addLayer={addLayer} removeLayer={removeLayer} />
          <section className="control-section"><div className="section-heading"><span>03 / Optimizer</span><em>SGD + mini-batch</em></div><div className="input-grid"><label>Learning rate<input type="number" min="0.001" max="10" step="0.05" value={config.learning_rate} disabled={training} onChange={(event) => updateConfig('learning_rate', Number(event.target.value))} /></label><label>Epochs<input type="number" min="1" max="10000" step="100" value={config.epochs} disabled={training} onChange={(event) => updateConfig('epochs', Number(event.target.value))} /></label><label>Batch size<input type="number" min="1" max="256" step="1" value={config.batch_size} disabled={training} onChange={(event) => updateConfig('batch_size', Number(event.target.value))} /></label><label>Random seed<input type="number" min="0" max="2147483647" step="1" value={config.seed} disabled={training} onChange={(event) => updateConfig('seed', Number(event.target.value))} /></label></div></section>
          <div className="rail-actions"><button className="primary-button" disabled={training || syncing || !snapshot} onClick={startTraining}><span className="button-glyph">▶</span>{training ? 'Training in progress' : 'Run training'}</button><button className="secondary-button" disabled={training || syncing} onClick={resetModel}>Reset model</button></div>
          <button className="diagnostic-button" onClick={runDiagnostic}>Run gradient check <span>→</span></button>
          {diagnostic && <div className={`diagnostic-result ${diagnostic.passed ? 'pass' : 'fail'}`}><span>{diagnostic.passed ? 'PASS' : 'CHECK'}</span><b>{Number(diagnostic.relative_error).toExponential(2)}</b><small>relative error</small></div>}
        </aside>
        <section className="center-stage"><div className="stage-heading"><div><span className="eyebrow">Live model topology</span><h1>Watch the update happen<span className="period">.</span></h1><p>Every connection below is a real parameter from the NumPy engine.</p></div><div className="stage-readouts"><div><small>EPOCH</small><strong>{snapshot?.status?.epoch ?? 0}<span>/{snapshot?.status?.total_epochs ?? config.epochs}</span></strong></div><div><small>LOSS</small><strong>{pretty(currentLoss, 6)}</strong></div></div></div><div className="instrument-frame"><div className="frame-label">NETWORK / {snapshot?.network?.layer_sizes?.join(' — ') || 'loading'}</div><NetworkView snapshot={snapshot} selected={selected} onNode={(layer, index) => setSelected({ type: 'node', layer, index })} onWeight={(layer, source, dest) => setSelected({ type: 'weight', layer, source, dest })} /><div className="frame-footer"><span>selected sample <b>#{String((snapshot?.dataset?.selected_index ?? 0) + 1).padStart(2, '0')}</b></span><span>prediction <b>{snapshot?.dataset?.selected_prediction?.map((value) => pretty(value, 5)).join(', ') || '—'}</b></span><span>target <b>{snapshot?.dataset?.selected_target?.map((value) => pretty(value, 5)).join(', ') || '—'}</b></span></div></div><div className="stage-note"><span className="note-mark">i</span><p>Connections use cyan for positive weights and coral for negative weights. Thickness reflects magnitude; neuron fill reflects activation strength.</p></div></section>
        <aside className="right-rail"><div className="rail-title"><span>Inspect / telemetry</span><small>provenance: backend snapshot</small></div><div className="inspector-card"><Inspector snapshot={snapshot} selected={selected} onClear={() => setSelected(null)} /></div><div className="telemetry-card"><div className="telemetry-heading"><span>Run telemetry</span><span className="live-dot" /></div><div className="telemetry-row"><span>dataset</span><b>{info?.name || '—'}</b></div><div className="telemetry-row"><span>loss function</span><b>{snapshot?.network?.loss_name || '—'}</b></div><div className="telemetry-row"><span>parameters</span><b>{snapshot?.network?.weights ? snapshot.network.weights.reduce((sum, matrix) => sum + matrix.flat().length, 0) : '—'}</b></div><div className="telemetry-row"><span>latest update</span><b>{snapshot?.status?.epoch ? `epoch ${snapshot.status.epoch}` : 'not started'}</b></div><div className="progress-track"><span style={{ width: `${Math.min(100, (snapshot?.status?.progress || 0) * 100)}%` }} /></div><div className="progress-caption"><span>progress</span><b>{Math.round((snapshot?.status?.progress || 0) * 100)}%</b></div></div>{error && <div className="error-card"><strong>Backend message</strong><span>{error}</span></div>}{notice && !error && <div className="notice-card"><span>{notice}</span></div>}</aside>
      </main>
      <footer className="bottom-trace"><LossPanel history={snapshot?.history || []} /></footer>
    </div>
  )
}

export default App

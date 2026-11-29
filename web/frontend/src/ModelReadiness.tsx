import React, { useEffect, useRef, useState } from 'react';

type BaseStatus = { status: string; missing: string[]; issues: string[]; hidden_size: number | null; weight_files: string[] };
type Readiness = {
  dataset: string;
  selected_device: string;
  status: string;
  model_loaded: boolean;
  devices: { torch_installed: boolean; cpu: boolean; cuda: boolean; mps: boolean; error: string | null };
  bases: Record<string, BaseStatus>;
  checkpoint: { status: string; issues: string[]; projector: { present: boolean; contents_inspected: boolean } };
  limitations: string[];
};
const titles: Record<string, string> = {
  files_ready: 'Files ready for a model-load check',
  missing_or_invalid_base_files: 'Base-model files need attention',
  invalid_checkpoint: 'Checkpoint needs attention',
  device_unavailable: 'Selected device is unavailable',
};

export function ReadinessDetails({ report }: { report: Readiness }) {
  return <div aria-label="Model readiness details">
    <p className="note" role="status">{titles[report.status] || report.status.replaceAll('_', ' ')}</p>
    <div className="metrics-grid">
      <div><small>DATASET CHECKPOINT</small><strong>{report.dataset}</strong></div>
      <div><small>SELECTED DEVICE</small><strong>{report.selected_device.toUpperCase()}</strong></div>
      <div><small>MODEL LOADED</small><strong>{report.model_loaded ? 'Yes' : 'No'}</strong></div>
    </div>
    <h3>Available runtime devices</h3>
    <ul>{(['cpu', 'cuda', 'mps'] as const).map(device => <li key={device}>
      {device.toUpperCase()}: {report.devices[device] ? 'Available' : 'Unavailable'}
    </li>)}</ul>
    {!report.devices.torch_installed && <p className="note">The tensor runtime is not available in this server environment.</p>}
    {report.devices.error && <p role="alert">{report.devices.error}</p>}
    <div className="table-wrap"><table aria-label="Base model assets">
      <thead><tr><th>Model</th><th>Status</th><th>Hidden size</th><th>Weight files</th></tr></thead>
      <tbody>{Object.entries(report.bases).map(([name, base]) => <tr key={name}>
        <th>{name.toUpperCase()}</th><td>{base.status.replaceAll('_', ' ')}</td>
        <td>{base.hidden_size ?? 'Unknown'}</td><td>{base.weight_files.length}</td>
      </tr>)}</tbody>
    </table></div>
    {Object.entries(report.bases).map(([name, base]) =>
      (base.missing.length > 0 || base.issues.length > 0) && <details key={name} open>
        <summary>{name.toUpperCase()} file findings</summary>
        <ul>{base.missing.map(file => <li key={file}>Missing or empty: <code>{file}</code></li>)}
          {base.issues.map((issue, index) => <li key={index}>{issue}</li>)}</ul>
      </details>,
    )}
    <h3>Adapter checkpoint</h3>
    <p>{report.checkpoint.status.replaceAll('_', ' ')} · projection file {report.checkpoint.projector.present ? 'present' : 'missing'}</p>
    {report.checkpoint.issues.length > 0 && <ul aria-label="Checkpoint findings">
      {report.checkpoint.issues.map((issue, index) => <li key={index}>{issue}</li>)}
    </ul>}
    <p className="small muted">These checks do not run inference or establish model accuracy.</p>
    <ul className="small muted">{report.limitations.map((limitation, index) => <li key={index}>{limitation}</li>)}</ul>
  </div>;
}

export default function ModelReadiness() {
  const [dataset, setDataset] = useState('Liberty');
  const [device, setDevice] = useState('auto');
  const [report, setReport] = useState<Readiness | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  const generation = useRef(0);

  useEffect(() => {
    const controller = new AbortController();
    const current = ++generation.current;
    setBusy(true); setReport(null); setError('');
    const query = new URLSearchParams({ dataset, device });
    fetch(`/api/evaluation/readiness?${query}`, { signal: controller.signal })
      .then(async response => {
        if (!response.ok) throw new Error(`Readiness check failed (${response.status}).`);
        return response.json() as Promise<Readiness>;
      })
      .then(value => { if (current === generation.current && !controller.signal.aborted) setReport(value); })
      .catch(reason => {
        if (!controller.signal.aborted && current === generation.current) {
          setError(reason instanceof Error ? reason.message : 'Readiness check failed.');
        }
      })
      .finally(() => { if (!controller.signal.aborted && current === generation.current) setBusy(false); });
    return () => controller.abort();
  }, [dataset, device, attempt]);

  return <section className="panel form-body" aria-label="Model readiness">
    <div><h2>Model readiness</h2><p>Inspect configured files and runtime devices without loading model weights.</p></div>
    <div className="mapping-grid">
      <label>Dataset checkpoint<select value={dataset} onChange={event => setDataset(event.target.value)}>
        {['BGL', 'HDFS', 'Liberty', 'Thunderbird'].map(value => <option key={value}>{value}</option>)}
      </select></label>
      <label>Execution device<select value={device} onChange={event => setDevice(event.target.value)}>
        {['auto', 'cpu', 'cuda', 'mps'].map(value => <option key={value} value={value}>{value.toUpperCase()}</option>)}
      </select></label>
    </div>
    <button className="button compact" disabled={busy} onClick={() => setAttempt(value => value + 1)}>
      {busy ? 'Checking files…' : 'Refresh readiness'}
    </button>
    {busy && <p role="status">Inspecting model files and device availability…</p>}
    {error && <div className="inline-error" role="alert">{error}</div>}
    {report && <ReadinessDetails report={report} />}
  </section>;
}

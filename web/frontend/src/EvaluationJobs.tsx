import ConfusionExplorer from './ConfusionExplorer';
import React, { useEffect, useRef, useState } from 'react';

type Job = {
  id: string;
  dataset: string;
  device: string;
  status: string;
  created: number;
  finished: number | null;
  processed: number;
  total: number | null;
  sample_limit: number;
  batch_size: number;
  metrics: Record<string, number> | null;
  error: string | null;
};
const active = (job: Job) => job.status === 'queued' || job.status === 'running';

async function request<T>(path: string, signal: AbortSignal, body?: unknown): Promise<T> {
  const response = await fetch(`/api/evaluation/jobs${path}`, {
    signal,
    ...(body === undefined ? {} : {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    }),
  });
  const value = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof value.detail === 'string' ? value.detail : `Evaluation request failed (${response.status}).`);
  return value as T;
}

export function JobDetails({ job }: { job: Job }) {
  return <div className="evaluation-job-details" aria-label="Selected evaluation job">
    <h3>{job.dataset} evaluation</h3>
    <dl>
      <div><dt>Status</dt><dd>{job.status.replaceAll('_', ' ')}</dd></div>
      <div><dt>Device</dt><dd>{job.device.toUpperCase()}</dd></div>
      <div><dt>Batch size</dt><dd>{job.batch_size}</dd></div>
      <div><dt>Sample limit</dt><dd>{job.sample_limit}</dd></div>
      <div><dt>Processed</dt><dd>{job.processed} / {job.total ?? 'determining dataset size'}</dd></div>
      <div><dt>Created</dt><dd>{new Date(job.created * 1000).toLocaleString()}</dd></div>
      {job.finished != null && <div><dt>Finished</dt><dd>{new Date(job.finished * 1000).toLocaleString()}</dd></div>}
    </dl>
    {active(job) && <progress aria-label="Evaluation progress" max={Math.max(job.total || job.sample_limit, 1)}
      value={job.total == null ? undefined : job.processed} />}
    {job.status === 'queued' && <p role="status">Waiting for the model worker. Only one evaluation runs at a time.</p>}
    {job.status === 'running' && <p role="status">Loading the checkpoint or processing batches. Progress advances after a batch is evaluated.</p>}
    {job.error && <p className="inline-error" role="alert">{job.error}</p>}
    {job.status === 'completed' && job.metrics && <div className="metrics-grid">
      {Object.entries(job.metrics).map(([name, value]) => <div key={name}>
        <small>{name.replaceAll('_', ' ').toUpperCase()}</small>
        <strong>{name === 'samples' ? value : `${(value * 100).toFixed(1)}%`}</strong>
      </div>)}
    </div>}
    {job.status === 'cancelled' && <p role="status">Cancelled before checkpoint execution started.</p>}
    {job.status === 'completed' && <div className="row" aria-label="Evaluation artifact downloads">
      {['predictions.csv', 'metrics.json', 'run.json'].map(filename => <a className="button compact" key={filename}
        href={`/api/evaluation/jobs/${encodeURIComponent(job.id)}/artifacts/${filename}`}>Download {filename}</a>)}
    </div>}
    <p className="small muted mono">Job: {job.id}</p>
  </div>;
}

export default function EvaluationJobs() {
  const [dataset, setDataset] = useState('Liberty');
  const [device, setDevice] = useState('auto');
  const [limit, setLimit] = useState(20);
  const [batchSize, setBatchSize] = useState(1);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [selected, setSelected] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const [refresh, setRefresh] = useState(0);
  const [pollError, setPollError] = useState('');
  const action = useRef<AbortController | null>(null);
  const actionBusy = useRef(false);
  useEffect(() => () => { action.current?.abort(); }, []);

  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const value = await request<{ items: Job[] }>('', controller.signal);
        if (!controller.signal.aborted) { setJobs(value.items); setPollError(''); }
      } catch (reason) {
        if (!controller.signal.aborted) setPollError(reason instanceof Error ? reason.message : 'Could not load jobs.');
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false);
          timer = setTimeout(poll, 3000);
        }
      }
    }
    void poll();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [refresh]);

  async function submit(path: string, body: unknown) {
    if (actionBusy.current) return;
    actionBusy.current = true;
    const controller = new AbortController();
    action.current = controller;
    setBusy(true); setError('');
    try {
      const job = await request<Job>(path, controller.signal, body);
      if (!controller.signal.aborted) {
        setJobs(previous => [job, ...previous.filter(item => item.id !== job.id)]);
        setSelected(job.id);
        setRefresh(value => value + 1);
      }
    } catch (reason) {
      if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : 'Could not start evaluation.');
    } finally {
      actionBusy.current = false;
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  const current = jobs.find(job => job.id === selected) || jobs[0];
  return <section className="panel form-body evaluation-jobs" aria-label="Checkpoint evaluation jobs">
    <div><h2>Run checkpoint evaluation</h2>
      <p>This starts actual model loading and inference on the configured test dataset. Check readiness first.</p></div>
    <form onSubmit={event => {
      event.preventDefault();
      void submit('', { dataset, device, limit, batch_size: batchSize });
    }}>
      <div className="mapping-grid">
        <label>Dataset<select value={dataset} onChange={event => setDataset(event.target.value)}>
          {['BGL', 'HDFS', 'Liberty', 'Thunderbird'].map(value => <option key={value}>{value}</option>)}
        </select></label>
        <label>Device<select value={device} onChange={event => setDevice(event.target.value)}>
          {['auto', 'cpu', 'cuda', 'mps'].map(value => <option key={value}>{value}</option>)}
        </select></label>
        <label>Sequence limit<input type="number" min={1} max={10000} required value={limit}
          onChange={event => setLimit(Number(event.target.value))} /></label>
        <label>Batch size<input type="number" min={1} max={16} required value={batchSize}
          onChange={event => setBatchSize(Number(event.target.value))} /></label>
      </div>
      <button className="button primary" disabled={busy || jobs.filter(active).length >= 3}>
        {busy ? 'Submitting…' : 'Start checkpoint evaluation'}
      </button>
      {jobs.filter(active).length >= 3 && <p className="note">The evaluation queue is full. Wait for an existing job to finish.</p>}
    </form>
    {error && <div className="inline-error" role="alert">{error}</div>}
    <div className="row spread"><h3>Evaluation jobs</h3>
      <button className="button compact" onClick={() => setRefresh(value => value + 1)}>Refresh jobs</button></div>
    {pollError && <p className="inline-error" role="alert">{pollError}</p>}
    {loading ? <p role="status">Loading evaluation jobs…</p> : jobs.length === 0 ? <p>No checkpoint evaluations have been requested.</p> :
      <div className="table-wrap"><table aria-label="Evaluation job history">
        <thead><tr><th>Dataset</th><th>Status</th><th>Progress</th><th>Actions</th></tr></thead>
        <tbody>{jobs.map(job => <tr key={job.id}>
          <th>{job.dataset}</th><td>{job.status.replaceAll('_', ' ')}</td>
          <td>{job.processed} / {job.total ?? 'pending'}</td>
          <td>{job.status === 'queued' && <button className="button compact" disabled={busy}
            aria-label={`Cancel queued evaluation ${job.id}`} onClick={() => void submit(`/${encodeURIComponent(job.id)}/cancel`, {})}>Cancel queued job</button>}
            <button className="text-button" onClick={() => setSelected(job.id)} aria-pressed={current?.id === job.id}>Details</button>
            {['failed', 'interrupted', 'cancelled'].includes(job.status) && <button className="button compact" disabled={busy}
              onClick={() => void submit(`/${encodeURIComponent(job.id)}/retry`, {})}>Retry</button>}</td>
        </tr>)}</tbody>
      </table></div>}
    {current && <JobDetails job={current} />}
    {current?.status === 'completed' && <ConfusionExplorer key={current.id} jobId={current.id} />}
  </section>;
}

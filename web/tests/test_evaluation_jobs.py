from contextlib import contextmanager
import sqlite3

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend import evaluation_jobs as jobs
from evaluation.runner import ProgressLoader


class DeferredExecutor:
    def __init__(self):
        self.pending = []

    def submit(self, function, *arguments):
        self.pending.append((function, arguments))

    def finish(self):
        function, arguments = self.pending.pop(0)
        function(*arguments)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    path = tmp_path / 'jobs.sqlite3'

    @contextmanager
    def db():
        connection = sqlite3.connect(path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    with db() as connection:
        jobs.initialize(connection)
    monkeypatch.setattr(jobs, 'DATA_ROOT', tmp_path / 'data')
    monkeypatch.setattr(jobs, 'OUTPUT_ROOT', tmp_path / 'outputs')
    dataset = jobs.DATA_ROOT / 'Liberty/test.csv'
    dataset.parent.mkdir(parents=True)
    dataset.write_text('Content,Label\nhello,0\n')
    monkeypatch.setattr(jobs.model_status, 'readiness', lambda *args: {'status': 'files_ready', 'selected_device': 'cpu'})
    executor = DeferredExecutor()
    calls = []

    def evaluate(settings, progress):
        calls.append(settings)
        progress(1, 1)
        return {'samples': 1, 'accuracy': 1.0}

    app = FastAPI()
    jobs.install(app, db, executor=executor, evaluator=evaluate)
    with TestClient(app) as client:
        yield client, executor, calls, db


def test_creation_does_not_execute_until_worker_runs(setup):
    client, executor, calls, db = setup
    job = client.post('/api/evaluation/jobs', json={}).json()
    assert job['status'] == 'queued'
    assert calls == []
    executor.finish()
    completed = client.get('/api/evaluation/jobs/' + job['id']).json()
    assert completed['status'] == 'completed'
    assert completed['processed'] == completed['total'] == 1
    assert completed['metrics']['accuracy'] == 1
    assert len(calls) == 1
    assert calls[0]['device'] == 'cpu'


def test_queue_has_a_fixed_bound(setup):
    client, executor, calls, db = setup
    for _ in range(3):
        assert client.post('/api/evaluation/jobs', json={}).status_code == 200
    assert client.post('/api/evaluation/jobs', json={}).status_code == 429
    executor.finish()
    assert client.post('/api/evaluation/jobs', json={}).status_code == 200


def test_restart_marks_unfinished_jobs_without_running_them(setup):
    client, executor, calls, db = setup
    job = client.post('/api/evaluation/jobs', json={}).json()
    with db() as connection:
        jobs.initialize(connection)
    executor.finish()
    assert calls == []
    assert client.get('/api/evaluation/jobs/' + job['id']).json()['status'] == 'interrupted'
    retry = client.post('/api/evaluation/jobs/' + job['id'] + '/retry').json()
    assert retry['id'] != job['id']


def test_unready_assets_and_missing_data_do_not_enqueue(setup, monkeypatch):
    client, executor, calls, db = setup
    monkeypatch.setattr(jobs.model_status, 'readiness', lambda *args: {'status': 'missing'})
    assert client.post('/api/evaluation/jobs', json={}).status_code == 409
    assert executor.pending == []


def test_missing_dataset_does_not_enqueue(setup):
    client, executor, calls, db = setup
    assert client.post('/api/evaluation/jobs', json={'dataset': 'BGL'}).status_code == 409
    assert executor.pending == []


def test_worker_failure_is_not_reported_as_completed(setup):
    client, executor, calls, db = setup
    job = client.post('/api/evaluation/jobs', json={}).json()
    function, args = executor.pending.pop()

    def fail(settings, progress):
        raise ValueError('Evaluation failed')

    jobs.execute_job(args[0], args[1], db, fail)
    result = client.get('/api/evaluation/jobs/' + job['id']).json()
    assert result['status'] == 'failed'
    assert result['metrics'] is None
    assert 'ValueError' in result['error']


def test_duplicate_worker_claim_does_not_repeat_evaluation(setup):
    client, executor, calls, db = setup
    client.post('/api/evaluation/jobs', json={})
    function, args = executor.pending[0]
    function(*args)
    function(*args)
    assert len(calls) == 1


def test_unknown_jobs_and_invalid_requests(setup):
    client, executor, calls, db = setup
    assert client.get('/api/evaluation/jobs/missing').status_code == 404
    assert client.post('/api/evaluation/jobs', json={'limit': 0}).status_code == 422
    assert client.post('/api/evaluation/jobs', json={'batch_size': 100}).status_code == 422
    assert client.post('/api/evaluation/jobs', json={'dataset': '../private'}).status_code == 422


def test_active_jobs_cannot_be_retried(setup):
    client, executor, calls, db = setup
    job = client.post('/api/evaluation/jobs', json={}).json()
    assert client.post('/api/evaluation/jobs/' + job['id'] + '/retry').status_code == 409
    assert len(client.get('/api/evaluation/jobs').json()['items']) == 1


def test_progress_is_recorded_after_batch_consumption():
    class Loader:
        dataset = [1, 2, 3]
        def __len__(self):
            return 2
        def __iter__(self):
            yield {'seq_positions': [1]}
            yield {'seq_positions': []}

    calls = []
    loader = ProgressLoader(Loader(), lambda *values: calls.append(values))
    iterator = iter(loader)
    next(iterator)
    assert calls == []
    next(iterator)
    assert calls == [(2, 3)]
    list(iterator)
    assert calls == [(2, 3), (3, 3)]


def test_runner_connects_loader_progress_and_output_metadata(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace
    pytest.importorskip('torch')
    from evaluation.runner import run_evaluation

    class Dataset:
        def __init__(self, path, max_samples):
            assert max_samples == 3
        def __len__(self):
            return 3

    class Loader:
        dataset = [1, 2, 3]
        def __len__(self):
            return 2
        def __iter__(self):
            yield {'seq_positions': [1]}
            yield {'seq_positions': []}

    def loader(dataset, tokenizer, batch_size):
        assert batch_size == 2
        assert tokenizer == 'tokenizer'
        return Loader()

    def evaluate(model, batches, device, output_dir):
        assert len(list(batches)) == 2
        assert str(device) == 'cpu'
        return {'samples': 3, 'accuracy': 1.0}

    monkeypatch.setitem(sys.modules, 'customDataset', SimpleNamespace(CustomDataset=Dataset))
    monkeypatch.setitem(sys.modules, 'model', SimpleNamespace(LogAnomalyModel=lambda *args, **kwargs: SimpleNamespace(Bert_tokenizer='tokenizer')))
    monkeypatch.setitem(sys.modules, 'eval', SimpleNamespace(build_eval_dataloader=loader, evalModel=evaluate))
    settings = {'data': 'data.csv', 'limit': 3, 'device': 'cpu', 'bert_path': 'bert',
                'llama_path': 'llama', 'checkpoint': 'checkpoint', 'batch_size': 2, 'output_dir': str(tmp_path / 'result')}
    progress = []
    result = run_evaluation(settings, lambda *values: progress.append(values))
    assert result['samples'] == 3
    assert progress == [(0, 3), (2, 3), (3, 3)]
    assert json.loads((tmp_path / 'result/run.json').read_text()) == settings



def test_cancelled_job_never_loads_a_model(setup):
    client, executor, calls, db = setup
    job = client.post('/api/evaluation/jobs', json={}).json()
    cancelled = client.post('/api/evaluation/jobs/' + job['id'] + '/cancel')
    assert cancelled.status_code == 200
    assert cancelled.json()['status'] == 'cancelled'
    assert cancelled.json()['finished'] is not None
    executor.finish()
    assert calls == []
    assert client.get('/api/evaluation/jobs/' + job['id']).json()['status'] == 'cancelled'


def test_cancellation_frees_a_queue_slot(setup):
    client, executor, calls, db = setup
    jobs = [client.post('/api/evaluation/jobs', json={}).json() for _ in range(3)]
    assert client.post('/api/evaluation/jobs', json={}).status_code == 429
    client.post('/api/evaluation/jobs/' + jobs[0]['id'] + '/cancel')
    assert client.post('/api/evaluation/jobs', json={}).status_code == 200


def test_running_or_completed_job_cannot_be_cancelled(setup):
    client, executor, calls, db = setup
    job = client.post('/api/evaluation/jobs', json={}).json()
    with db() as connection:
        connection.execute("UPDATE evaluation_jobs SET status='running' WHERE id=?", (job['id'],))
    assert client.post('/api/evaluation/jobs/' + job['id'] + '/cancel').status_code == 409
    with db() as connection:
        connection.execute("UPDATE evaluation_jobs SET status='completed' WHERE id=?", (job['id'],))
    assert client.post('/api/evaluation/jobs/' + job['id'] + '/cancel').status_code == 409


def test_cancelled_job_can_be_retried_as_a_new_job(setup):
    client, executor, calls, db = setup
    job = client.post('/api/evaluation/jobs', json={}).json()
    client.post('/api/evaluation/jobs/' + job['id'] + '/cancel')
    retry = client.post('/api/evaluation/jobs/' + job['id'] + '/retry')
    assert retry.status_code == 200
    assert retry.json()['id'] != job['id']
    assert retry.json()['status'] == 'queued'


def test_cancel_unknown_or_already_cancelled_job(setup):
    client, executor, calls, db = setup
    assert client.post('/api/evaluation/jobs/missing/cancel').status_code == 404
    job = client.post('/api/evaluation/jobs', json={}).json()
    endpoint = '/api/evaluation/jobs/' + job['id'] + '/cancel'
    assert client.post(endpoint).status_code == 200
    assert client.post(endpoint).status_code == 409

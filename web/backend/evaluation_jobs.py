"""Persist explicit evaluation requests and serialize model execution."""
import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, Field
from . import model_status

PROJECT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get('EVALUATION_DATA_ROOT', PROJECT / 'data'))
OUTPUT_ROOT = Path(os.environ.get('EVALUATION_OUTPUT_ROOT', PROJECT / 'outputs/evaluation_jobs'))
EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix='checkpoint-evaluation')


class JobInput(BaseModel):
    dataset: Literal['BGL', 'HDFS', 'Liberty', 'Thunderbird'] = 'Liberty'
    device: Literal['auto', 'cpu', 'cuda', 'mps'] = 'auto'
    batch_size: int = Field(default=1, ge=1, le=16)
    limit: int = Field(default=20, ge=1, le=10000)


def initialize(connection):
    connection.execute('''CREATE TABLE IF NOT EXISTS evaluation_jobs (
        id TEXT PRIMARY KEY, dataset TEXT NOT NULL, device TEXT NOT NULL,
        batch_size INTEGER NOT NULL, sample_limit INTEGER NOT NULL,
        status TEXT NOT NULL, created REAL NOT NULL, finished REAL,
        processed INTEGER NOT NULL DEFAULT 0, total INTEGER,
        metrics TEXT, error TEXT, output_dir TEXT NOT NULL)''')
    connection.execute(
        "UPDATE evaluation_jobs SET status='interrupted', finished=?, error=? WHERE status IN ('queued','running')",
        (time.time(), 'The server restarted before this evaluation finished. Submit a retry to run it again.'),
    )


def job_record(row):
    result = dict(row)
    result['metrics'] = json.loads(result['metrics']) if result['metrics'] else None
    return result


def execute_job(identifier, settings, db, evaluator):
    with db() as connection:
        claimed = connection.execute(
            "UPDATE evaluation_jobs SET status='running' WHERE id=? AND status='queued'", (identifier,),
        ).rowcount
    if not claimed:
        return

    def progress(processed, total):
        with db() as connection:
            connection.execute('UPDATE evaluation_jobs SET processed=?, total=? WHERE id=?',
                               (processed, total, identifier))

    try:
        if evaluator is None:
            from evaluation.runner import run_evaluation
            evaluator = run_evaluation
        metrics = evaluator(settings, progress)
        with db() as connection:
            connection.execute(
                "UPDATE evaluation_jobs SET status='completed', finished=?, metrics=? WHERE id=?",
                (time.time(), json.dumps(metrics, allow_nan=False), identifier),
            )
    except Exception as error:
        with db() as connection:
            connection.execute(
                "UPDATE evaluation_jobs SET status='failed', finished=?, error=? WHERE id=?",
                (time.time(), f'{type(error).__name__}: {str(error)[:400]}', identifier),
            )


def install(app, db, executor=None, evaluator=None):
    executor = EXECUTOR if executor is None else executor

    def get(identifier):
        with db() as connection:
            row = connection.execute('SELECT * FROM evaluation_jobs WHERE id=?', (identifier,)).fetchone()
            if row is None:
                raise HTTPException(404, 'Evaluation job not found')
            return job_record(row)

    @app.post('/api/evaluation/jobs')
    def create(body: JobInput):
        ready = model_status.readiness(body.dataset, body.device)
        if ready['status'] != 'files_ready':
            raise HTTPException(409, 'Model assets or device are not ready. Review the readiness panel.')
        data = DATA_ROOT / body.dataset / 'test.csv'
        if not data.is_file():
            raise HTTPException(409, 'The configured test dataset is missing.')
        identifier = uuid.uuid4().hex
        output = OUTPUT_ROOT / identifier
        with db() as connection:
            connection.execute('BEGIN IMMEDIATE')
            count = connection.execute("SELECT COUNT(*) FROM evaluation_jobs WHERE status IN ('queued','running')").fetchone()[0]
            if count >= 3:
                raise HTTPException(429, 'The evaluation queue is full. Wait for a job to finish.')
            connection.execute(
                'INSERT INTO evaluation_jobs (id,dataset,device,batch_size,sample_limit,status,created,output_dir) VALUES(?,?,?,?,?,?,?,?)',
                (identifier, body.dataset, ready['selected_device'], body.batch_size, body.limit, 'queued', time.time(), str(output)),
            )
        settings = {
            'dataset': body.dataset, 'device': ready['selected_device'], 'batch_size': body.batch_size,
            'limit': body.limit, 'data': str(data), 'output_dir': str(output),
            'bert_path': str(model_status.MODEL_ROOT / 'bert-base-uncased'),
            'llama_path': str(model_status.MODEL_ROOT / 'Meta-Llama-3-8B'),
            'checkpoint': str(model_status.CHECKPOINT_ROOT / f'ft_model_{body.dataset}'),
        }
        try:
            executor.submit(execute_job, identifier, settings, db, evaluator)
        except Exception:
            with db() as connection:
                connection.execute("UPDATE evaluation_jobs SET status='failed', finished=?, error=? WHERE id=?",
                                   (time.time(), 'The evaluation worker could not start.', identifier))
        return get(identifier)

    @app.get('/api/evaluation/jobs')
    def jobs():
        with db() as connection:
            return {'items': [job_record(row) for row in connection.execute(
                'SELECT * FROM evaluation_jobs ORDER BY created DESC LIMIT 50',
            )]}

    @app.get('/api/evaluation/jobs/{identifier}')
    def detail(identifier: str):
        return get(identifier)

    @app.post('/api/evaluation/jobs/{identifier}/retry')
    def retry(identifier: str):
        previous = get(identifier)
        if previous['status'] not in ('failed', 'interrupted', 'cancelled'):
            raise HTTPException(409, 'Only failed, interrupted, or cancelled jobs can be retried.')
        return create(JobInput(dataset=previous['dataset'], device=previous['device'],
                               batch_size=previous['batch_size'], limit=previous['sample_limit']))

    @app.post('/api/evaluation/jobs/{identifier}/cancel')
    def cancel(identifier: str):
        get(identifier)
        with db() as connection:
            # The worker claims queued jobs atomically, so cancellation cannot stop a running model.
            changed = connection.execute(
                "UPDATE evaluation_jobs SET status='cancelled', finished=? WHERE id=? AND status='queued'",
                (time.time(), identifier),
            ).rowcount
        if not changed:
            raise HTTPException(409, 'Only queued evaluations can be cancelled.')
        return get(identifier)

"""Read completed evaluation artifacts without loading a checkpoint."""
from pathlib import Path
from typing import Literal

from fastapi import HTTPException, Query
from fastapi.responses import FileResponse
from evaluation.predictions import PredictionFormatError, read_predictions
from . import evaluation_jobs
from pydantic import BaseModel, Field
from evaluation.paired import compare_predictions


def prediction_page(path, outcome='all', search='', page=1, size=25):
    items = []
    counts = dict(tp=0, fp=0, tn=0, fn=0, excluded=0)
    matched = 0
    start = (page - 1) * size
    needle = search.casefold()
    for record in read_predictions(path):
        category = record.outcome or 'excluded'
        counts[category] += 1
        if outcome != 'all' and category != outcome:
            continue
        if needle and needle not in (record.identifier + '\n' + record.response).casefold():
            continue
        if start <= matched < start + size:
            items.append({
                'sequence_id': record.identifier,
                'label': record.label,
                'prediction': record.prediction,
                'outcome': category,
                'response': record.response,
                'score': record.score,
                'source_line': record.source_line,
            })
        matched += 1
    return {
        'items': items, 'total': matched, 'page': page, 'size': size,
        'pages': (matched + size - 1) // size,
        'outcome_counts': counts,
    }


def prediction_artifact(db, identifier):
    with db() as connection:
        row = connection.execute('SELECT status, output_dir, dataset FROM evaluation_jobs WHERE id=?', (identifier,)).fetchone()
    if row is None:
        raise HTTPException(404, 'Evaluation job not found')
    if row['status'] != 'completed':
        raise HTTPException(409, 'Prediction results are available only after successful evaluation.')
    directory = Path(row['output_dir']).resolve()
    try:
        directory.relative_to(evaluation_jobs.OUTPUT_ROOT.resolve())
    except ValueError:
        raise HTTPException(409, 'The stored artifacts are outside the configured evaluation output directory.') from None
    path = (directory / 'predictions.csv').resolve()
    try:
        path.relative_to(directory)
    except ValueError:
        raise HTTPException(409, 'The prediction artifact resolves outside its job directory.') from None
    if not path.is_file():
        raise HTTPException(404, 'The prediction artifact is missing.')
    return path, row['dataset']


class ComparisonInput(BaseModel):
    left_job: str = Field(min_length=1, max_length=64)
    right_job: str = Field(min_length=1, max_length=64)
    example_limit: int = Field(default=25, ge=1, le=100)


def install(app, db):
    @app.get('/api/evaluation/jobs/{identifier}/results')
    def results(
        identifier: str,
        outcome: Literal['all', 'tp', 'fp', 'tn', 'fn', 'excluded'] = 'all',
        search: str = Query('', max_length=200),
        page: int = Query(1, ge=1),
        size: int = Query(25, ge=1, le=100),
    ):
        path, dataset = prediction_artifact(db, identifier)
        # Keep memory bounded by retaining only the requested page while counting outcomes.
        try:
            report = prediction_page(path, outcome, search, page, size)
        except (PredictionFormatError, UnicodeError):
            raise HTTPException(422, 'The prediction artifact is malformed.') from None
        except OSError:
            raise HTTPException(409, 'The prediction artifact could not be read.') from None
        return {'job_id': identifier, **report}

    @app.post('/api/evaluation/compare')
    def compare(body: ComparisonInput):
        if body.left_job == body.right_job:
            raise HTTPException(422, 'Choose two different evaluation jobs.')
        left_path, left_dataset = prediction_artifact(db, body.left_job)
        right_path, right_dataset = prediction_artifact(db, body.right_job)
        if left_dataset != right_dataset:
            raise HTTPException(422, 'Choose jobs using the same dataset profile.')
        try:
            report = compare_predictions(read_predictions(left_path), read_predictions(right_path), body.example_limit)
        except (ValueError, UnicodeError):
            raise HTTPException(422, 'Prediction files contain invalid or duplicate records.') from None
        except OSError:
            raise HTTPException(409, 'A prediction artifact could not be read.') from None
        return {'left_job': body.left_job, 'right_job': body.right_job, 'dataset': left_dataset, **report}

    @app.get('/api/evaluation/jobs/{identifier}/artifacts/{filename}')
    def artifact(identifier: str, filename: Literal['predictions.csv', 'metrics.json', 'run.json']):
        prediction_path, dataset = prediction_artifact(db, identifier)
        directory = prediction_path.parent
        path = (directory / filename).resolve()
        try:
            path.relative_to(directory)
        except ValueError:
            raise HTTPException(409, 'The artifact resolves outside its job directory.') from None
        if not path.is_file():
            raise HTTPException(404, 'The requested artifact is missing.')
        return FileResponse(path, filename=f'{identifier}-{filename}',
                            media_type='text/csv' if filename.endswith('.csv') else 'application/json')

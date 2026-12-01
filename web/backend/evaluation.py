"""Build evaluation summaries from uploaded prediction CSV text."""
from dataclasses import asdict
import os
from typing import Literal
from evaluation.training_history import load_history
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from evaluation.metrics import summarize
from evaluation.thresholds import threshold_report
from evaluation.predictions import PredictionColumns, PredictionFormatError, read_predictions

router = APIRouter(prefix='/api/evaluation', tags=['evaluation'])


class ColumnMapping(BaseModel):
    identifier: str = 'sequence_index'
    label: str = 'label'
    prediction: str = 'prediction'
    response: str = 'response'
    score: str = 'score'
    group: str = 'group'


class ReportInput(BaseModel):
    name: str = Field(default='Evaluation report', min_length=1, max_length=100)
    csv_text: str = Field(min_length=1, max_length=4000000)
    columns: ColumnMapping = Field(default_factory=ColumnMapping)


@router.get('/capabilities')
def capabilities():
    return {
        'format': 'csv',
        'maximum_characters': 4000000,
        'default_columns': asdict(PredictionColumns()),
        'labels': ['0', '1', 'normal', 'anomalous'],
        'missing_outcomes': 'excluded_from_metrics',
        'undefined_metrics': None,
        'loads_models': False,
    }


@router.post('/reports')
def report(body: ReportInput):
    columns = PredictionColumns(**body.columns.model_dump())
    try:
        # Temporary storage lets the API share the streaming file reader with the CLI.
        with TemporaryDirectory(prefix='evaluation-report-') as temporary:
            path = Path(temporary) / 'predictions.csv'
            path.write_text(body.csv_text, encoding='utf-8')
            summary = summarize(read_predictions(path, columns))
    except PredictionFormatError as error:
        raise HTTPException(422, str(error)) from None
    if summary['coverage']['total'] == 0:
        raise HTTPException(422, 'The CSV contains no prediction records.')
    return {
        'name': body.name,
        'origin': 'uploaded_predictions',
        'columns': asdict(columns),
        **summary,
    }


@router.post('/thresholds')
def thresholds(body: ReportInput):
    columns = PredictionColumns(**body.columns.model_dump())
    try:
        with TemporaryDirectory(prefix='evaluation-thresholds-') as temporary:
            path = Path(temporary) / 'predictions.csv'
            path.write_text(body.csv_text, encoding='utf-8')
            result = threshold_report(read_predictions(path, columns))
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    return {'name': body.name, **result}


@router.get('/training-history')
def training_history(dataset: Literal['BGL', 'HDFS', 'Liberty', 'Thunderbird'] = 'Liberty'):
    root = Path(os.environ.get('EVALUATION_TRAINING_ROOT', Path(__file__).resolve().parents[2] / 'outputs/training'))
    path = root / dataset / 'training.json'
    if not path.is_file():
        raise HTTPException(404, 'No saved training history exists for this dataset.')
    try:
        return load_history(path)
    except (ValueError, KeyError, TypeError):
        raise HTTPException(422, 'The saved training history is malformed.') from None
    except OSError:
        raise HTTPException(409, 'Training history could not be read.') from None


class GroupReportInput(ReportInput):
    minimum_support: int = Field(default=5, ge=1, le=100000)
    maximum_groups: int = Field(default=100, ge=1, le=1000)


@router.post('/groups')
def groups(body: GroupReportInput):
    from evaluation.groups import group_report

    columns = PredictionColumns(**body.columns.model_dump())
    try:
        with TemporaryDirectory(prefix='evaluation-groups-') as temporary:
            path = Path(temporary) / 'predictions.csv'
            path.write_text(body.csv_text, encoding='utf-8')
            result = group_report(read_predictions(path, columns), body.minimum_support, body.maximum_groups)
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    if not result['overall']['coverage']['total']:
        raise HTTPException(422, 'The CSV contains no prediction records.')
    return {'name': body.name, **result}


class TrainingComparisonInput(BaseModel):
    left_json: str = Field(min_length=1, max_length=1000000)
    right_json: str = Field(min_length=1, max_length=1000000)


@router.post('/training-comparison')
def training_comparison(body: TrainingComparisonInput):
    import json
    from evaluation.training_compare import compare_training

    try:
        return compare_training(json.loads(body.left_json), json.loads(body.right_json))
    except (ValueError, TypeError, RecursionError):
        raise HTTPException(422, 'Both files must contain valid recorded training metadata.') from None

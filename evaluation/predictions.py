"""Read saved predictions without importing model or web dependencies."""
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional


@dataclass(frozen=True)
class PredictionColumns:
    identifier: str = 'sequence_index'
    label: str = 'label'
    prediction: str = 'prediction'
    response: str = 'response'
    score: str = 'score'
    group: str = 'group'


@dataclass(frozen=True)
class PredictionRecord:
    identifier: str
    label: Optional[int]
    prediction: Optional[int]
    response: str = ''
    score: Optional[float] = None
    group: str = ''
    source_line: int = 0

    @property
    def evaluated(self):
        return self.label is not None and self.prediction is not None

    @property
    def outcome(self):
        if not self.evaluated:
            return None
        if self.label == 1:
            return 'tp' if self.prediction == 1 else 'fn'
        return 'fp' if self.prediction == 1 else 'tn'


class PredictionFormatError(ValueError):
    """A prediction file cannot be interpreted using the selected columns."""


def parse_label(value, field, line):
    text = '' if value is None else str(value).strip().lower()
    if not text:
        return None
    labels = {'0': 0, '1': 1, 'normal': 0, 'anomalous': 1}
    if text not in labels:
        raise PredictionFormatError(
            f'Line {line}: {field} must be 0, 1, normal, anomalous, or empty; got {text!r}.'
        )
    return labels[text]


def parse_score(value, line):
    if value is None or not str(value).strip():
        return None
    try:
        score = float(value)
    except (ValueError, TypeError):
        raise PredictionFormatError(f'Line {line}: score must be a number.') from None
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise PredictionFormatError(f'Line {line}: score must be finite and between zero and one.')
    return score


def read_predictions(path, columns=PredictionColumns()) -> Iterator[PredictionRecord]:
    """Yield records in file order, preserving unknown outcomes as missing values."""
    path = Path(path)
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames
        if not headers:
            raise PredictionFormatError('The prediction file has no CSV header.')
        if len(set(headers)) != len(headers):
            raise PredictionFormatError('The CSV header contains duplicate column names.')
        required = (columns.identifier, columns.label, columns.prediction)
        if len(set(required)) != len(required):
            raise PredictionFormatError('Identifier, label, and prediction must use different columns.')
        missing = [name for name in required if name not in headers]
        if missing:
            raise PredictionFormatError('Missing CSV columns: ' + ', '.join(missing))
        for row in reader:
            line = reader.line_num
            if None in row:
                raise PredictionFormatError(f'Line {line}: row has more fields than the header.')
            identifier = row[columns.identifier]
            if identifier is None or not identifier.strip():
                raise PredictionFormatError(f'Line {line}: sequence identifier is empty.')
            if row[columns.label] is None or row[columns.prediction] is None:
                raise PredictionFormatError(f'Line {line}: required fields are missing.')
            yield PredictionRecord(
                identifier=identifier,
                label=parse_label(row[columns.label], columns.label, line),
                prediction=parse_label(row[columns.prediction], columns.prediction, line),
                response=row.get(columns.response) or '',
                score=parse_score(row.get(columns.score), line),
                group=row.get(columns.group) or '',
                source_line=line,
            )

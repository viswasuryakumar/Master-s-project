"""Validate and normalize the settings accepted by the training entry point."""
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
from pathlib import Path
import shlex

STAGES = ('llama', 'projector', 'projector_bert', 'all')
PATH_FIELDS = ('data', 'bert_path', 'llama_path', 'checkpoint', 'output_dir')


@dataclass(frozen=True)
class TrainingConfig:
    dataset: str = 'Liberty'
    data: str = None
    bert_path: str = 'models/bert-base-uncased'
    llama_path: str = 'models/Meta-Llama-3-8B'
    checkpoint: str = None
    output_dir: str = None
    device: str = 'auto'
    batch_size: int = 4
    accumulation_steps: int = 4
    epochs: tuple = (1, 1, 1, 2)
    learning_rates: tuple = (5e-4, 5e-4, 5e-5, 5e-5)
    minority_ratio: float = .3
    warmup_samples: int = 1000
    max_samples: int = 0
    max_content_len: int = 100
    max_seq_len: int = 128
    seed: int = 42

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict):
            raise ValueError('Training configuration must be a JSON object.')
        unknown = set(value) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError('Unknown training settings: ' + ', '.join(sorted(unknown)))
        settings = dict(value)
        for key in ('epochs', 'learning_rates'):
            if key in settings:
                if not isinstance(settings[key], (list, tuple)) or len(settings[key]) != 4:
                    raise ValueError(f'{key} must contain exactly four stage values.')
                settings[key] = tuple(settings[key])
        config = cls(**settings)
        config.validate()
        return config

    def validate(self):
        if self.dataset not in ('BGL', 'HDFS', 'Liberty', 'Thunderbird'):
            raise ValueError('Unknown dataset profile.')
        if self.device not in ('auto', 'cpu', 'cuda', 'mps'):
            raise ValueError('Unknown training device.')
        for key in PATH_FIELDS:
            value = getattr(self, key)
            if value is None and key in ('data', 'checkpoint', 'output_dir'):
                continue
            if not isinstance(value, str) or not value.strip() or '\x00' in value:
                raise ValueError(f'{key} must be a nonempty path string.')
        for key in ('batch_size', 'accumulation_steps', 'warmup_samples', 'max_content_len', 'max_seq_len'):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f'{key} must be a positive integer.')
        if type(self.max_samples) is not int or self.max_samples < 0:
            raise ValueError('max_samples must be a nonnegative integer.')
        if type(self.seed) is not int or not 0 <= self.seed < 2 ** 32:
            raise ValueError('seed must be an integer in the NumPy seed range.')
        if len(self.epochs) != 4 or any(type(item) is not int or item < 0 for item in self.epochs) or not any(self.epochs):
            raise ValueError('epochs needs four nonnegative integers with at least one active stage.')
        if len(self.learning_rates) != 4 or any(type(item) not in (int, float) or not math.isfinite(item) or item <= 0 for item in self.learning_rates):
            raise ValueError('learning_rates needs four finite positive numbers.')
        if type(self.minority_ratio) not in (int, float) or not math.isfinite(self.minority_ratio) or not 0 < self.minority_ratio < 1:
            raise ValueError('minority_ratio must be strictly between zero and one.')

    def to_dict(self):
        self.validate()
        return json.loads(json.dumps(asdict(self), allow_nan=False))

    def fingerprint(self):
        encoded = json.dumps(self.to_dict(), sort_keys=True, separators=(',', ':')).encode()
        return hashlib.sha256(encoded).hexdigest()

    def resolved(self, root):
        self.validate()
        root = Path(root).resolve()
        values = self.to_dict()
        values['data'] = values['data'] or f'data/{self.dataset}/train.csv'
        values['output_dir'] = values['output_dir'] or f'outputs/training/{self.dataset}'
        for key in PATH_FIELDS:
            if values[key] is not None:
                path = Path(values[key]).expanduser()
                values[key] = str((root / path).resolve())
        return values

    def argv(self, root, python='python'):
        settings = self.resolved(root)
        arguments = [str(python), str(Path(root).resolve() / 'train.py')]
        for field in fields(self):
            value = settings[field.name]
            if value is None:
                continue
            arguments.append('--' + field.name.replace('_', '-'))
            if isinstance(value, list):
                arguments.extend(str(item) for item in value)
            else:
                arguments.append(str(value))
        return arguments

    def command(self, root, python='python'):
        return shlex.join(self.argv(root, python))

    def stage_plan(self):
        self.validate()
        return [{'stage': stage, 'epochs': count, 'learning_rate': rate, 'enabled': count > 0}
                for stage, count, rate in zip(STAGES, self.epochs, self.learning_rates)]


def load_config(path):
    return TrainingConfig.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))


def compare_configs(left, right):
    a, b = left.to_dict(), right.to_dict()
    return [{'field': key, 'left': a[key], 'right': b[key]} for key in sorted(a) if a[key] != b[key]]

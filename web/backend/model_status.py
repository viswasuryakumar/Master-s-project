"""Report configured model assets without loading neural-network weights."""
import importlib.util
import json
import os
from pathlib import Path
from typing import Literal

from fastapi import APIRouter
from evaluation.checkpoints import inspect_checkpoint

router = APIRouter(prefix='/api/evaluation', tags=['evaluation'])
PROJECT = Path(__file__).resolve().parents[2]
MODEL_ROOT = Path(os.environ.get('MODEL_ROOT', PROJECT / 'models'))
CHECKPOINT_ROOT = Path(os.environ.get('CHECKPOINT_ROOT', PROJECT))


def device_capabilities():
    capabilities = {'torch_installed': False, 'cpu': False, 'cuda': False, 'mps': False, 'error': None}
    if importlib.util.find_spec('torch') is None:
        return capabilities
    try:
        import torch
        capabilities.update(torch_installed=True, cpu=True, cuda=torch.cuda.is_available(),
                            mps=hasattr(torch.backends, 'mps') and torch.backends.mps.is_available())
    except (ImportError, OSError, RuntimeError) as error:
        capabilities['error'] = f'Tensor runtime could not initialize: {type(error).__name__}'
    return capabilities


def inspect_base(directory, tokenizer_files):
    directory = Path(directory)
    missing = []
    issues = []
    config = {}
    for filename in ('config.json', *tokenizer_files):
        path = directory / filename
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(filename)
    config_path = directory / 'config.json'
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text())
            if not isinstance(config, dict):
                raise ValueError('Configuration must be an object.')
        except (ValueError, OSError) as error:
            issues.append(f'Cannot read model configuration: {type(error).__name__}')
            config = {}
    index = directory / 'model.safetensors.index.json'
    weight_files = []
    if index.is_file():
        try:
            mapping = json.loads(index.read_text())['weight_map']
            weight_files = sorted(set(mapping.values()))
            if not weight_files:
                raise ValueError('The weight index is empty.')
            for filename in weight_files:
                path = (directory / filename).resolve()
                try:
                    path.relative_to(directory.resolve())
                except ValueError:
                    raise ValueError('A weight shard is outside the configured directory.') from None
                if not path.is_file() or path.stat().st_size == 0:
                    missing.append(filename)
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as error:
            issues.append(f'Cannot read weight index: {error}')
    else:
        weight_files = ['model.safetensors']
        weight = directory / weight_files[0]
        if not weight.is_file() or weight.stat().st_size == 0:
            missing.append('model.safetensors or a complete shard index')
    return {'missing': missing, 'issues': issues, 'hidden_size': config.get('hidden_size'),
            'weight_files': weight_files, 'status': 'missing' if missing else 'invalid' if issues else 'files_present'}


@router.get('/readiness')
def readiness(dataset: Literal['BGL', 'HDFS', 'Liberty', 'Thunderbird'] = 'Liberty',
              device: Literal['auto', 'cpu', 'cuda', 'mps'] = 'auto'):
    capabilities = device_capabilities()
    selected = device
    if selected == 'auto':
        selected = 'cuda' if capabilities['cuda'] else 'mps' if capabilities['mps'] else 'cpu'
    bases = {
        'bert': inspect_base(MODEL_ROOT / 'bert-base-uncased', ('vocab.txt',)),
        'llama': inspect_base(MODEL_ROOT / 'Meta-Llama-3-8B', ('tokenizer.json', 'tokenizer_config.json')),
    }
    checkpoint = inspect_checkpoint(CHECKPOINT_ROOT / f'ft_model_{dataset}',
                                    bases['bert']['hidden_size'], bases['llama']['hidden_size'])
    files_present = all(item['status'] == 'files_present' for item in bases.values())
    status = 'files_ready'
    if not files_present:
        status = 'missing_or_invalid_base_files'
    elif checkpoint['status'] != 'structurally_valid':
        status = 'invalid_checkpoint'
    elif not capabilities[selected]:
        status = 'device_unavailable'
    return {
        'dataset': dataset, 'requested_device': device, 'selected_device': selected,
        'devices': capabilities, 'bases': bases, 'checkpoint': checkpoint, 'status': status,
        'model_loaded': False,
        'limitations': ['File readiness does not verify quantization support, available memory, projector contents, or successful inference.'],
    }

"""Inspect adapter files without deserializing executable checkpoint objects."""
import json
import math
import struct
from pathlib import Path

DTYPE_BYTES = {'F64': 8, 'F32': 4, 'F16': 2, 'BF16': 2, 'I64': 8, 'I32': 4, 'I16': 2, 'I8': 1, 'U8': 1, 'BOOL': 1}


def inspect_tensor_file(path):
    path = Path(path)
    size = path.stat().st_size
    with path.open('rb') as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError('The tensor file has no complete header length.')
        header_size = struct.unpack('<Q', prefix)[0]
        if header_size > 8 * 1024 * 1024 or header_size > size - 8:
            raise ValueError('The tensor header exceeds the available file size.')
        header = json.loads(stream.read(header_size))
    if not isinstance(header, dict):
        raise ValueError('The tensor header must be an object.')
    data_size = size - 8 - header_size
    tensors = []
    intervals = []
    for name, entry in header.items():
        if name == '__metadata__':
            continue
        shape = entry['shape']
        dtype = entry['dtype']
        start, end = entry['data_offsets']
        if any(type(dimension) is not int or dimension < 0 for dimension in shape):
            raise ValueError(f'{name}: invalid tensor shape.')
        if dtype not in DTYPE_BYTES:
            raise ValueError(f'{name}: unsupported tensor dtype {dtype}.')
        expected = math.prod(shape) * DTYPE_BYTES[dtype]
        if type(start) is not int or type(end) is not int or not 0 <= start <= end <= data_size or end - start != expected:
            raise ValueError(f'{name}: tensor offsets do not match shape and dtype.')
        intervals.append((start, end))
        tensors.append({'name': name, 'shape': shape, 'dtype': dtype, 'parameters': math.prod(shape)})
    if not tensors:
        raise ValueError('The tensor file contains no tensors.')
    previous = 0
    for start, end in sorted(intervals):
        if start != previous:
            raise ValueError('Tensor data contains gaps or overlapping ranges.')
        previous = end
    if previous != data_size:
        raise ValueError('The tensor payload contains unreferenced bytes.')
    return {'bytes': size, 'tensor_count': len(tensors), 'parameters': sum(item['parameters'] for item in tensors), 'tensors': tensors}


def inspect_adapter(directory, expected_input_size=None):
    directory = Path(directory)
    result = {'path': str(directory), 'issues': [], 'rank': None, 'task_type': None, 'weights': None}
    config_path = directory / 'adapter_config.json'
    weights_path = directory / 'adapter_model.safetensors'
    try:
        config = json.loads(config_path.read_text())
        rank = config.get('r')
        result.update(rank=rank, task_type=config.get('task_type'), base_model=config.get('base_model_name_or_path'))
        if type(rank) is not int or rank <= 0:
            result['issues'].append('Adapter rank must be a positive integer.')
        if config.get('peft_type') != 'LORA':
            result['issues'].append('Expected a LoRA adapter configuration.')
    except (OSError, ValueError, AttributeError) as error:
        result['issues'].append(f'Cannot read adapter configuration: {error}')
        rank = None
    try:
        weights = inspect_tensor_file(weights_path)
        result['weights'] = weights
        low_rank = [item for item in weights['tensors'] if 'lora_A' in item['name'] or 'lora_B' in item['name']]
        if not low_rank:
            result['issues'].append('No LoRA matrices were found.')
        for tensor in low_rank:
            shape = tensor['shape']
            if len(shape) != 2:
                result['issues'].append(f"{tensor['name']}: expected a matrix.")
                continue
            axis = 0 if 'lora_A' in tensor['name'] else 1
            if rank is not None and shape[axis] != rank:
                result['issues'].append(f"{tensor['name']}: rank differs from adapter configuration.")
            if expected_input_size is not None and 'lora_A' in tensor['name'] and shape[1] != expected_input_size:
                result['issues'].append(f"{tensor['name']}: input size differs from the selected base model.")
    except (OSError, ValueError, KeyError, TypeError) as error:
        result['issues'].append(f'Cannot inspect adapter weights: {error}')
    result['status'] = 'invalid' if result['issues'] else 'structurally_valid'
    return result


def inspect_checkpoint(directory, bert_hidden_size=None, llama_hidden_size=None):
    directory = Path(directory)
    adapters = {
        'bert': inspect_adapter(directory / 'Bert_ft', bert_hidden_size),
        'llama': inspect_adapter(directory / 'Llama_ft', llama_hidden_size),
    }
    projector = directory / 'projector.pt'
    projector_present = projector.is_file() and projector.stat().st_size > 0
    issues = [f'{name}: {issue}' for name, adapter in adapters.items() for issue in adapter['issues']]
    if not projector_present:
        issues.append('Projection weights are missing or empty.')
    return {
        'path': str(directory),
        'status': 'invalid' if issues else 'structurally_valid',
        'adapters': adapters,
        'projector': {'present': projector_present, 'bytes': projector.stat().st_size if projector_present else 0, 'contents_inspected': False},
        'issues': issues,
        'model_loaded': False,
        'limitations': ['Projection tensor contents, base-weight compatibility, and device execution require a model load check.'],
    }

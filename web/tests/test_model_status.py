import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend import model_status


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(model_status, 'MODEL_ROOT', tmp_path / 'models')
    monkeypatch.setattr(model_status, 'CHECKPOINT_ROOT', tmp_path / 'checkpoints')
    monkeypatch.setattr(model_status, 'device_capabilities', lambda: {
        'torch_installed': True, 'cpu': True, 'cuda': False, 'mps': False, 'error': None,
    })
    app = FastAPI()
    app.include_router(model_status.router)
    with TestClient(app) as session:
        yield session


def base(directory, tokenizer_files):
    directory.mkdir(parents=True)
    (directory / 'config.json').write_text('{"hidden_size":4}')
    (directory / 'model.safetensors').write_bytes(b'not loaded by file inspection')
    for name in tokenizer_files:
        (directory / name).write_text('placeholder tokenizer asset')


def test_missing_files_are_explained_without_loading_models(client):
    report = client.get('/api/evaluation/readiness').json()
    assert report['status'] == 'missing_or_invalid_base_files'
    assert report['model_loaded'] is False
    assert 'config.json' in report['bases']['bert']['missing']
    assert report['selected_device'] == 'cpu'


def test_dataset_and_device_are_constrained(client):
    assert client.get('/api/evaluation/readiness?dataset=unknown').status_code == 422
    assert client.get('/api/evaluation/readiness?device=unknown').status_code == 422


def test_single_weight_file_and_missing_tokenizer(tmp_path):
    base(tmp_path / 'bert', ['vocab.txt'])
    report = model_status.inspect_base(tmp_path / 'bert', ['vocab.txt'])
    assert report['status'] == 'files_present'
    assert report['hidden_size'] == 4
    assert model_status.inspect_base(tmp_path / 'bert', ['missing.json'])['status'] == 'missing'


def test_shard_index_checks_every_weight_file(tmp_path):
    base(tmp_path / 'bert', ['vocab.txt'])
    folder = tmp_path / 'bert'
    (folder / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'a': 'first.safetensors', 'b': 'second.safetensors'}}))
    (folder / 'first.safetensors').write_bytes(b'first')
    report = model_status.inspect_base(folder, ['vocab.txt'])
    assert report['missing'] == ['second.safetensors']


def test_shard_index_cannot_escape_model_directory(tmp_path):
    base(tmp_path / 'bert', ['vocab.txt'])
    (tmp_path / 'outside.safetensors').write_bytes(b'outside')
    (tmp_path / 'bert/model.safetensors.index.json').write_text('{"weight_map":{"a":"../outside.safetensors"}}')
    report = model_status.inspect_base(tmp_path / 'bert', ['vocab.txt'])
    assert report['issues']
    assert report['status'] == 'invalid'


def test_malformed_configuration_is_reported(tmp_path):
    base(tmp_path / 'bert', ['vocab.txt'])
    (tmp_path / 'bert/config.json').write_text('broken')
    assert model_status.inspect_base(tmp_path / 'bert', ['vocab.txt'])['issues']


def test_auto_prefers_available_accelerator(client, monkeypatch):
    monkeypatch.setattr(model_status, 'device_capabilities', lambda: {
        'torch_installed': True, 'cpu': True, 'cuda': False, 'mps': True, 'error': None,
    })
    assert client.get('/api/evaluation/readiness').json()['selected_device'] == 'mps'


def test_explicit_device_is_not_silently_changed(client):
    report = client.get('/api/evaluation/readiness?device=cuda&dataset=HDFS').json()
    assert report['selected_device'] == 'cuda'
    assert report['devices']['cuda'] is False
    assert report['dataset'] == 'HDFS'


def test_files_ready_does_not_claim_runtime_validation(client, monkeypatch):
    monkeypatch.setattr(model_status, 'inspect_base', lambda *args: {'status': 'files_present', 'hidden_size': 4})
    monkeypatch.setattr(model_status, 'inspect_checkpoint', lambda *args: {'status': 'structurally_valid'})
    report = client.get('/api/evaluation/readiness').json()
    assert report['status'] == 'files_ready'
    assert report['limitations']
    assert report['model_loaded'] is False
    report = client.get('/api/evaluation/readiness?device=cuda').json()
    assert report['status'] == 'device_unavailable'

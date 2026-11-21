import json
from pathlib import Path
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.experiment_progress import router
from experiments.sweeps import expand_sweep


@pytest.fixture
def setup(tmp_path, monkeypatch):
    plans = tmp_path / 'review'
    outputs = tmp_path / 'runs'
    monkeypatch.setenv('EXPERIMENT_PLANS_ROOT', str(plans))
    monkeypatch.setenv('EXPERIMENT_OUTPUT_ROOT', str(outputs))
    bundle = plans / 'example'
    bundle.mkdir(parents=True)
    plan = expand_sweep({}, tmp_path, outputs)
    (bundle / 'plan.json').write_text(json.dumps(plan))
    app = FastAPI()
    app.include_router(router)
    return TestClient(app), bundle, plan


def test_list_named_bundles(setup):
    client, _, _ = setup
    assert client.get('/api/experiments/plans').json() == {'items': [{'id': 'example'}]}


def test_progress_has_no_model_load(setup):
    client, _, _ = setup
    response = client.get('/api/experiments/plans/example/progress')
    assert response.status_code == 200
    assert response.json()['states']['pending'] == 1
    assert not response.json()['model_loaded']


def test_unknown_plan(setup):
    assert setup[0].get('/api/experiments/plans/unknown/progress').status_code == 404


def test_external_output_root_rejected(setup, tmp_path):
    client, bundle, _ = setup
    external = expand_sweep({}, tmp_path, tmp_path / 'outside')
    (bundle / 'plan.json').write_text(json.dumps(external))
    assert client.get('/api/experiments/plans/example/progress').status_code == 422


def test_symlink_plan_rejected(setup, tmp_path):
    client, bundle, _ = setup
    (bundle / 'plan.json').unlink()
    other = tmp_path / 'other.json'
    other.write_text('{}')
    (bundle / 'plan.json').symlink_to(other)
    assert client.get('/api/experiments/plans').json()['items'] == []
    assert client.get('/api/experiments/plans/example/progress').status_code == 404


def test_malformed_plan(setup):
    client, bundle, _ = setup
    (bundle / 'plan.json').write_text('{')
    assert client.get('/api/experiments/plans/example/progress').status_code == 422


def test_invalid_bundle_name(setup):
    assert setup[0].get('/api/experiments/plans/.hidden/progress').status_code == 422

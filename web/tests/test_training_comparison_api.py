import json
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.evaluation import router


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def test_empty_histories_are_explicit(client):
    response = client.post('/api/evaluation/training-comparison', json={'left_json': '{}', 'right_json': '{}'})
    assert response.status_code == 200
    assert response.json()['stages'] == []
    assert not response.json()['recorded_configuration_matches']


def test_configuration_differences(client):
    response = client.post('/api/evaluation/training-comparison', json={
        'left_json': json.dumps({'dataset': 'BGL'}), 'right_json': json.dumps({'dataset': 'Liberty'}),
    })
    assert response.json()['different_fields'] == ['dataset']


@pytest.mark.parametrize('text', ['{', '[]', 'null', '{"stages":[{}]}', '{"stages":null}'])
def test_invalid_metadata(client, text):
    response = client.post('/api/evaluation/training-comparison', json={'left_json': text, 'right_json': '{}'})
    assert response.status_code == 422


def test_request_size_limit(client):
    response = client.post('/api/evaluation/training-comparison', json={'left_json': ' ' * 1000001, 'right_json': '{}'})
    assert response.status_code == 422

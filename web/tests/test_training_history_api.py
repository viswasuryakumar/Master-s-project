import json
from test_evaluation_api import client


def test_missing_history_has_an_explicit_state(client, tmp_path, monkeypatch):
    monkeypatch.setenv('EVALUATION_TRAINING_ROOT', str(tmp_path))
    assert client.get('/api/evaluation/training-history?dataset=Liberty').status_code == 404


def test_valid_history_and_invalid_dataset(client, tmp_path, monkeypatch):
    monkeypatch.setenv('EVALUATION_TRAINING_ROOT', str(tmp_path))
    folder = tmp_path / 'Liberty'
    folder.mkdir()
    (folder / 'training.json').write_text(json.dumps({'dataset': 'Liberty', 'stages': []}))
    response = client.get('/api/evaluation/training-history?dataset=Liberty')
    assert response.status_code == 200
    assert response.json()['status'] == 'empty'
    assert client.get('/api/evaluation/training-history?dataset=unknown').status_code == 422


def test_malformed_history_is_not_a_successful_empty_report(client, tmp_path, monkeypatch):
    monkeypatch.setenv('EVALUATION_TRAINING_ROOT', str(tmp_path))
    folder = tmp_path / 'Liberty'
    folder.mkdir()
    for text in ('broken', '[]', '{"stages":[{"stage":"all","history":null}]}'):
        (folder / 'training.json').write_text(text)
        assert client.get('/api/evaluation/training-history?dataset=Liberty').status_code == 422

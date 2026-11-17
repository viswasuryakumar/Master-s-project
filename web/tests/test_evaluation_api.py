import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.evaluation import router


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as session:
        yield session


def upload(client, text, **settings):
    return client.post('/api/evaluation/reports', json={'csv_text': text, **settings})


def test_capabilities_describe_saved_predictions(client):
    response = client.get('/api/evaluation/capabilities')
    assert response.status_code == 200
    assert response.json()['loads_models'] is False
    assert response.json()['default_columns']['identifier'] == 'sequence_index'


def test_known_confusion_report(client):
    response = upload(client, 'sequence_index,label,prediction\na,1,1\nb,0,1\nc,1,0\nd,0,0\n')
    assert response.status_code == 200
    report = response.json()
    assert report['confusion'] == {'tp': 1, 'fp': 1, 'tn': 1, 'fn': 1}
    assert report['metrics']['accuracy'] == 0.5
    assert report['origin'] == 'uploaded_predictions'


def test_missing_predictions_are_not_counted_as_normal(client):
    response = upload(client, 'sequence_index,label,prediction\na,1,\nb,,0\nc,0,0\n')
    report = response.json()
    assert report['coverage']['evaluated'] == 1
    assert report['coverage']['excluded'] == 2
    assert report['confusion']['fn'] == 0


def test_undefined_metrics_are_json_null(client):
    report = upload(client, 'sequence_index,label,prediction\na,0,0\n').json()
    assert report['metrics']['recall'] is None
    assert report['metrics']['precision'] is None
    assert report['metrics']['accuracy'] == 1


def test_custom_mapping_and_report_name(client):
    response = upload(client, 'id,truth,guess\nx,normal,anomalous\n', name='Held-out results',
                      columns={'identifier': 'id', 'label': 'truth', 'prediction': 'guess'})
    assert response.status_code == 200
    assert response.json()['name'] == 'Held-out results'
    assert response.json()['confusion']['fp'] == 1


@pytest.mark.parametrize('text', [
    'sequence_index,label\na,0\n',
    'sequence_index,label,prediction\na,normal,unknown\n',
    'sequence_index,label,prediction\n,0,0\n',
    'sequence_index,label,prediction\n',
    'sequence_index,label,prediction,score\na,0,0,nan\n',
])
def test_invalid_files_return_actionable_errors(client, text):
    response = upload(client, text)
    assert response.status_code == 422
    assert isinstance(response.json()['detail'], str)


def test_repeated_reports_do_not_share_counters(client):
    first = upload(client, 'sequence_index,label,prediction\na,1,1\n').json()
    second = upload(client, 'sequence_index,label,prediction\na,0,0\n').json()
    assert first['confusion']['tp'] == 1
    assert second['confusion']['tp'] == 0
    assert second['coverage']['total'] == 1


def test_utf8_bom_is_supported(client):
    response = upload(client, '\ufeffsequence_index,label,prediction\n日本語,0,0\n')
    assert response.status_code == 200


def test_empty_request_is_rejected(client):
    assert client.post('/api/evaluation/reports', json={}).status_code == 422

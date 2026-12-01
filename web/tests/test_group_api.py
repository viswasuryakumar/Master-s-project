import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.evaluation import router


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def test_report_contains_group_support(client):
    response = client.post('/api/evaluation/groups', json={
        'csv_text': 'sequence_index,label,prediction,group\na,1,1,west\nb,0,1,east\n',
        'minimum_support': 1,
    })
    assert response.status_code == 200
    result = response.json()
    assert result['group_count'] == 2
    assert result['eligible_groups'] == 2
    assert result['metric_ranges']['accuracy']['spread'] == 1


def test_custom_columns(client):
    response = client.post('/api/evaluation/groups', json={
        'csv_text': 'id,truth,guess,region\na,0,0,north\n',
        'columns': {'identifier': 'id', 'label': 'truth', 'prediction': 'guess', 'group': 'region'},
    })
    assert response.status_code == 200
    assert response.json()['groups'][0]['group'] == 'north'


def test_absent_group_column_reports_ungrouped(client):
    response = client.post('/api/evaluation/groups', json={'csv_text': 'sequence_index,label,prediction\na,1,1\n'})
    assert response.json()['group_count'] == 0
    assert response.json()['ungrouped']['coverage']['total'] == 1


@pytest.mark.parametrize('text', ['wrong,header\na,b\n', 'sequence_index,label,prediction\na,bad,1\n',
                                  'sequence_index,label,prediction\n'])
def test_invalid_input(client, text):
    assert client.post('/api/evaluation/groups', json={'csv_text': text}).status_code == 422


def test_group_limit(client):
    response = client.post('/api/evaluation/groups', json={
        'csv_text': 'sequence_index,label,prediction,group\na,1,1,a\nb,1,1,b\n', 'maximum_groups': 1,
    })
    assert response.status_code == 422
    assert 'distinct groups' in response.json()['detail']


def test_nonpositive_support(client):
    assert client.post('/api/evaluation/groups', json={'csv_text': 'x', 'minimum_support': 0}).status_code == 422

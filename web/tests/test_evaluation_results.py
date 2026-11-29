from contextlib import contextmanager
import csv
from pathlib import Path
import sqlite3

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend import evaluation_jobs, evaluation_results


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation_jobs, 'OUTPUT_ROOT', tmp_path / 'outputs')
    database = tmp_path / 'jobs.sqlite3'

    @contextmanager
    def db():
        connection = sqlite3.connect(database)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    output = evaluation_jobs.OUTPUT_ROOT / 'job-1'
    output.mkdir(parents=True)
    path = output / 'predictions.csv'
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['sequence_index', 'label', 'prediction', 'response'])
        writer.writerows([
            ['a', 1, 1, 'anomalous'], ['b', 0, 1, 'ANOMALOUS'],
            ['c', 1, 0, 'normal'], ['d', 0, 0, 'normal'], ['e', 1, '', 'unclassified'],
        ])
    with db() as connection:
        evaluation_jobs.initialize(connection)
        connection.execute(
            "INSERT INTO evaluation_jobs (id,dataset,device,batch_size,sample_limit,status,created,output_dir) VALUES('job-1','Liberty','cpu',1,5,'completed',1,?)",
            (str(output),),
        )
    app = FastAPI()
    evaluation_results.install(app, db)
    with TestClient(app) as client:
        yield client, path, db


def test_counts_and_page_boundaries(setup):
    client, path, db = setup
    first = client.get('/api/evaluation/jobs/job-1/results?size=2').json()
    second = client.get('/api/evaluation/jobs/job-1/results?size=2&page=2').json()
    assert first['outcome_counts'] == {'tp': 1, 'fp': 1, 'tn': 1, 'fn': 1, 'excluded': 1}
    assert first['total'] == 5 and first['pages'] == 3
    assert [row['sequence_id'] for row in first['items']] == ['a', 'b']
    assert [row['sequence_id'] for row in second['items']] == ['c', 'd']


@pytest.mark.parametrize('outcome, identifier', [('tp', 'a'), ('fp', 'b'), ('fn', 'c'), ('tn', 'd'), ('excluded', 'e')])
def test_each_outcome_filter(setup, outcome, identifier):
    client, path, db = setup
    report = client.get(f'/api/evaluation/jobs/job-1/results?outcome={outcome}').json()
    assert report['total'] == 1
    assert report['items'][0]['sequence_id'] == identifier
    assert sum(report['outcome_counts'].values()) == 5


def test_search_is_case_insensitive_and_combines_with_outcome(setup):
    client, path, db = setup
    assert client.get('/api/evaluation/jobs/job-1/results?search=AnOmAlOuS').json()['total'] == 2
    assert client.get('/api/evaluation/jobs/job-1/results?search=AnOmAlOuS&outcome=fp').json()['total'] == 1
    assert client.get('/api/evaluation/jobs/job-1/results?search=absent').json()['items'] == []


def test_abstentions_are_not_false_negatives(setup):
    client, path, db = setup
    row = client.get('/api/evaluation/jobs/job-1/results?outcome=excluded').json()['items'][0]
    assert row['prediction'] is None
    assert row['label'] == 1


def test_out_of_range_page_returns_no_rows(setup):
    client, path, db = setup
    report = client.get('/api/evaluation/jobs/job-1/results?page=100').json()
    assert report['items'] == [] and report['total'] == 5


@pytest.mark.parametrize('query', ['size=101', 'page=0', 'size=0', 'outcome=unknown'])
def test_invalid_query_settings(setup, query):
    client, path, db = setup
    assert client.get('/api/evaluation/jobs/job-1/results?' + query).status_code == 422


def test_unfinished_and_unknown_jobs(setup):
    client, path, db = setup
    assert client.get('/api/evaluation/jobs/missing/results').status_code == 404
    with db() as connection:
        connection.execute("UPDATE evaluation_jobs SET status='failed'")
    assert client.get('/api/evaluation/jobs/job-1/results').status_code == 409


def test_missing_or_malformed_artifact(setup):
    client, path, db = setup
    path.write_text('wrong,header\n1,2\n')
    assert client.get('/api/evaluation/jobs/job-1/results').status_code == 422
    path.unlink()
    assert client.get('/api/evaluation/jobs/job-1/results').status_code == 404


def test_artifacts_stay_inside_configured_output_directory(setup, tmp_path):
    client, path, db = setup
    with db() as connection:
        connection.execute('UPDATE evaluation_jobs SET output_dir=?', (str(tmp_path),))
    assert client.get('/api/evaluation/jobs/job-1/results').status_code == 409


def test_reading_results_does_not_change_the_artifact(setup):
    client, path, db = setup
    original = path.read_bytes()
    client.get('/api/evaluation/jobs/job-1/results?outcome=fn')
    assert path.read_bytes() == original



def test_prediction_symlink_cannot_escape_the_job_directory(setup, tmp_path):
    client, path, db = setup
    outside = tmp_path / 'outside.csv'
    outside.write_text(path.read_text())
    path.unlink()
    path.symlink_to(outside)
    assert client.get('/api/evaluation/jobs/job-1/results').status_code == 409


def test_download_returns_original_prediction_bytes(setup):
    client, path, db = setup
    response = client.get('/api/evaluation/jobs/job-1/artifacts/predictions.csv')
    assert response.status_code == 200
    assert response.content == path.read_bytes()
    assert 'attachment' in response.headers['content-disposition']
    assert 'job-1-predictions.csv' in response.headers['content-disposition']


def test_download_allows_only_known_artifacts(setup):
    client, path, db = setup
    assert client.get('/api/evaluation/jobs/job-1/artifacts/private.json').status_code == 422
    assert client.get('/api/evaluation/jobs/job-1/artifacts/metrics.json').status_code == 404
    (path.parent / 'metrics.json').write_text('{"accuracy":0.5}')
    assert client.get('/api/evaluation/jobs/job-1/artifacts/metrics.json').json() == {'accuracy': 0.5}


def test_json_artifact_symlink_cannot_escape(setup, tmp_path):
    client, path, db = setup
    outside = tmp_path / 'private.json'
    outside.write_text('{"private":true}')
    (path.parent / 'run.json').symlink_to(outside)
    assert client.get('/api/evaluation/jobs/job-1/artifacts/run.json').status_code == 409


def test_unfinished_jobs_do_not_expose_downloads(setup):
    client, path, db = setup
    with db() as connection:
        connection.execute("UPDATE evaluation_jobs SET status='running'")
    assert client.get('/api/evaluation/jobs/job-1/artifacts/predictions.csv').status_code == 409

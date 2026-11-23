import json
from pathlib import Path

from backend.evaluation import router
from test_evaluation_results import setup
from test_paired_api import second_job


def reporting_client(setup):
    client, path, db = setup
    client.app.include_router(router)
    return client, path


def test_saved_report_and_prediction_explorer_agree(setup):
    client, path = reporting_client(setup)
    report = client.post('/api/evaluation/reports', json={'csv_text': path.read_text()}).json()
    rows = client.get('/api/evaluation/jobs/job-1/results').json()
    assert report['confusion'] == {name: rows['outcome_counts'][name] for name in ('tp', 'fp', 'tn', 'fn')}
    assert report['coverage']['excluded'] == rows['outcome_counts']['excluded']
    assert report['coverage']['total'] == rows['total']
    for outcome in ('tp', 'fp', 'tn', 'fn', 'excluded'):
        filtered = client.get('/api/evaluation/jobs/job-1/results', params={'outcome': outcome}).json()
        assert filtered['total'] == rows['outcome_counts'][outcome]


def test_paired_metrics_match_individual_reports_on_the_same_cohort(setup):
    client, path = reporting_client(setup)
    second_job(setup)
    first = client.post('/api/evaluation/reports', json={'csv_text': path.read_text()}).json()
    other_path = path.parent.parent / 'job-2/predictions.csv'
    second = client.post('/api/evaluation/reports', json={'csv_text': other_path.read_text()}).json()
    paired = client.post('/api/evaluation/compare', json={'left_job': 'job-1', 'right_job': 'job-2'}).json()
    assert paired['left']['metrics'] == first['metrics']
    assert paired['right']['metrics'] == second['metrics']
    assert paired['metric_deltas_right_minus_left']['accuracy'] == 0.25
    assert paired['coverage']['evaluated_pairs'] == 4


def test_threshold_analysis_does_not_modify_saved_classifications(setup):
    client, path = reporting_client(setup)
    original = path.read_bytes()
    text = 'sequence_index,label,prediction,score\na,0,1,0.1\nb,1,0,0.9\n'
    direct = client.post('/api/evaluation/reports', json={'csv_text': text}).json()
    sweep = client.post('/api/evaluation/thresholds', json={'csv_text': text}).json()
    middle = next(row for row in sweep['curve'] if row['threshold'] == 0.5)
    assert direct['metrics']['accuracy'] == 0
    assert middle['metrics']['accuracy'] == 1
    assert path.read_bytes() == original
    assert client.post('/api/evaluation/thresholds', json={'csv_text': path.read_text()}).status_code == 422


def test_training_history_recovery_and_stage_totals(setup, tmp_path, monkeypatch):
    client, path = reporting_client(setup)
    monkeypatch.setenv('EVALUATION_TRAINING_ROOT', str(tmp_path))
    endpoint = '/api/evaluation/training-history?dataset=Liberty'
    assert client.get(endpoint).status_code == 404
    history = tmp_path / 'Liberty/training.json'
    history.parent.mkdir()
    history.write_text('broken')
    assert client.get(endpoint).status_code == 422
    history.write_text(json.dumps({'epochs': [1, 0, 0, 0], 'stages': [{'stage': 'llama', 'history': [
        {'epoch': 1, 'loss': 2, 'optimizer_updates': 3, 'target_tokens': 12, 'class_token_accuracy': None},
    ]}]}))
    result = client.get(endpoint).json()
    assert result['total_optimizer_updates'] == 3
    assert result['stages'][0]['status'] == 'complete'
    assert result['stages'][0]['loss_change'] is None


def test_invalid_upload_does_not_poison_the_next_report(setup):
    client, path = reporting_client(setup)
    assert client.post('/api/evaluation/reports', json={'csv_text': 'bad,file\n1,2'}).status_code == 422
    response = client.post('/api/evaluation/reports', json={'csv_text': path.read_text()})
    assert response.status_code == 200
    assert response.json()['coverage']['total'] == 5

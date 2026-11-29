from test_evaluation_api import client


def test_threshold_api_uses_supplied_scores(client):
    response = client.post('/api/evaluation/thresholds', json={
        'csv_text': 'sequence_index,label,prediction,score\na,0,1,0.2\nb,1,0,0.8\n',
    })
    assert response.status_code == 200
    report = response.json()
    assert report['coverage']['evaluated'] == 2
    middle = next(row for row in report['curve'] if row['threshold'] == 0.5)
    assert middle['metrics']['accuracy'] == 1


def test_threshold_api_does_not_invent_missing_scores(client):
    response = client.post('/api/evaluation/thresholds', json={
        'csv_text': 'sequence_index,label,prediction\na,1,1\n',
    })
    assert response.status_code == 422
    assert 'No supplied scores' in response.json()['detail']

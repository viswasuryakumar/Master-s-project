from test_evaluation_results import setup


def second_job(setup, dataset='Liberty'):
    client, path, db = setup
    output = path.parent.parent / 'job-2'
    output.mkdir()
    content = path.read_text().replace('b,0,1,ANOMALOUS', 'b,0,0,normal')
    (output / 'predictions.csv').write_text(content)
    with db() as connection:
        connection.execute(
            "INSERT INTO evaluation_jobs (id,dataset,device,batch_size,sample_limit,status,created,output_dir) VALUES('job-2',?,'cpu',1,5,'completed',2,?)",
            (dataset, str(output)),
        )


def test_paired_api_compares_shared_completed_results(setup):
    client, path, db = setup
    second_job(setup)
    response = client.post('/api/evaluation/compare', json={'left_job': 'job-1', 'right_job': 'job-2'})
    assert response.status_code == 200
    report = response.json()
    assert report['coverage']['evaluated_pairs'] == 4
    assert report['coverage']['excluded_shared'] == 1
    assert report['metric_deltas_right_minus_left']['accuracy'] == 0.25
    assert report['paired_outcomes']['right_only_correct'] == 1


def test_same_job_and_different_datasets_are_rejected(setup):
    client, path, db = setup
    assert client.post('/api/evaluation/compare', json={'left_job': 'job-1', 'right_job': 'job-1'}).status_code == 422
    second_job(setup, dataset='HDFS')
    assert client.post('/api/evaluation/compare', json={'left_job': 'job-1', 'right_job': 'job-2'}).status_code == 422


def test_unavailable_jobs_are_not_compared(setup):
    client, path, db = setup
    assert client.post('/api/evaluation/compare', json={'left_job': 'job-1', 'right_job': 'missing'}).status_code == 404
    second_job(setup)
    with db() as connection:
        connection.execute("UPDATE evaluation_jobs SET status='running' WHERE id='job-2'")
    assert client.post('/api/evaluation/compare', json={'left_job': 'job-1', 'right_job': 'job-2'}).status_code == 409


def test_duplicate_ids_fail_without_changing_the_results(setup):
    client, path, db = setup
    second_job(setup)
    other = path.parent.parent / 'job-2/predictions.csv'
    other.write_text(other.read_text() + 'a,1,1,anomalous\n')
    before = other.read_bytes()
    response = client.post('/api/evaluation/compare', json={'left_job': 'job-1', 'right_job': 'job-2'})
    assert response.status_code == 422
    assert other.read_bytes() == before

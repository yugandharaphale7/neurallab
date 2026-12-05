from fastapi.testclient import TestClient

from backend.app import app


client = TestClient(app)


def test_health_and_dataset_contract():
    assert client.get('/api/health').json()['status'] == 'ok'
    names = [item['name'] for item in client.get('/api/datasets').json()]
    assert names == ['and', 'or', 'xor', 'circle', 'spiral', 'linear']


def test_zero_hidden_layer_and_actual_snapshot_contract():
    response = client.post('/api/session', json={
        'dataset': 'linear',
        'hidden_layers': [],
        'learning_rate': 0.05,
        'epochs': 5,
        'batch_size': 8,
        'seed': 3,
    })
    assert response.status_code == 200
    snapshot = response.json()
    assert snapshot['network']['layer_sizes'] == [1, 1]
    assert snapshot['network']['loss_name'] == 'mse'
    assert set(snapshot['network']['updates'][0]) == {'before', 'gradient', 'after'}


def test_invalid_configuration_has_field_level_error():
    response = client.post('/api/session', json={
        'dataset': 'xor',
        'hidden_layers': [{'neurons': 4, 'activation': 'not-an-activation'}],
        'learning_rate': 0.8,
        'epochs': 10,
        'batch_size': 4,
        'seed': 7,
    })
    assert response.status_code == 400
    assert 'Hidden activation' in response.json()['detail']

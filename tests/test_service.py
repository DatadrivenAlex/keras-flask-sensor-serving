import pytest

from sensor_service import MODEL_VERSION, create_app, train

DATA = {'vibration': 0.9, 'temperature': 0.4, 'pressure': 0.2}


@pytest.fixture(scope='module')
def client(tmp_path_factory):
    path = tmp_path_factory.mktemp('model') / 'pump.keras'
    metrics = train(path, steps=25)
    assert metrics['test_rows'] == 384 and 0 <= metrics['brier'] <= 1
    return create_app(path).test_client()


def test_health_identifies_loaded_model(client):
    assert client.get('/health').json == {'status': 'ready', 'model': MODEL_VERSION}


def test_end_to_end_prediction(client):
    response = client.post('/predict', json=DATA)
    assert response.status_code == 200
    assert 0 <= response.json['alarm_score'] <= 1
    assert response.json['alarm'] == (response.json['alarm_score'] >= 0.5)


@pytest.mark.parametrize('data', [[], {'temperature': 0.3}, DATA | {'vibration': True},
                                  DATA | {'vibration': 1.01}, DATA | {'other': 0.5}])
def test_validation(client, data):
    assert client.post('/predict', json=data).status_code == 400


def test_content_type(client):
    assert client.post('/predict', data='{}').status_code == 415

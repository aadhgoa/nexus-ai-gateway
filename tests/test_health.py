from fastapi.testclient import TestClient

from app.main import create_application


def test_health_endpoint() -> None:
    app = create_application()

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["service"] == "Nexus AI Gateway"
    assert data["version"] == "0.1.0"

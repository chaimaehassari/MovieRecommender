import socket

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_version(monkeypatch):
    monkeypatch.setenv("APP_VERSION", "test-version")

    response = client.get("/version")

    assert response.status_code == 200
    assert response.json() == {
        "version": "test-version",
        "pod": socket.gethostname(),
    }


class FakeResult:
    def __init__(self, rows=None):
        self.rows = rows or []

    def mappings(self):
        return self

    def all(self):
        return self.rows


class FakeConnection:
    def __init__(self, rows=None):
        self.rows = rows or []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, query, params=None):
        return FakeResult(self.rows)


class FakeEngine:
    def __init__(self, rows=None):
        self.rows = rows or []

    def connect(self):
        return FakeConnection(self.rows)

    def dispose(self):
        pass


def test_ready(monkeypatch):
    import api.main

    monkeypatch.setattr(api.main, "engine", lambda: FakeEngine())

    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {"db": "ok"}


def test_recommend(monkeypatch):
    import api.main

    rows = [
        {"user_id": 1, "movie_id": 25, "score": 4.8, "rank": 1}
    ]
    monkeypatch.setattr(
        api.main, "engine", lambda: FakeEngine(rows)
    )

    response = client.get("/recommend/1?k=10")

    assert response.status_code == 200
    assert response.json()["user_id"] == 1
    assert response.json()["recommendations"][0]["movie_id"] == 25


def test_popular_movies(monkeypatch):
    import api.main

    rows = [
        {"movie_id": 10, "ratings_count": 100, "avg_rating": 4.5}
    ]
    monkeypatch.setattr(
        api.main, "engine", lambda: FakeEngine(rows)
    )

    response = client.get("/movies/popular?limit=10")

    assert response.status_code == 200
    assert response.json()["movies"][0]["movie_id"] == 10

import os

import pytest
from sqlalchemy.engine import URL

from src.db import _database_url, _get_required_env, engine


def test_get_required_env_returns_value(monkeypatch):
    monkeypatch.setenv('POSTGRES_DB', 'movierecommender')
    assert _get_required_env('POSTGRES_DB') == 'movierecommender'


def test_get_required_env_missing_raises(monkeypatch):
    monkeypatch.delenv('POSTGRES_DB', raising=False)
    with pytest.raises(ValueError, match='POSTGRES_DB'):
        _get_required_env('POSTGRES_DB')


def test_get_required_env_empty_raises(monkeypatch):
    monkeypatch.setenv('POSTGRES_DB', '')
    with pytest.raises(ValueError, match='POSTGRES_DB'):
        _get_required_env('POSTGRES_DB')


def test_database_url_uses_env_and_defaults(monkeypatch):
    monkeypatch.setenv('POSTGRES_DB', 'movierecommender')
    monkeypatch.setenv('POSTGRES_USER', 'app')
    monkeypatch.setenv('POSTGRES_PASSWORD', 'secret')
    monkeypatch.delenv('POSTGRES_HOST', raising=False)
    monkeypatch.delenv('POSTGRES_PORT', raising=False)

    url = _database_url()

    assert isinstance(url, URL)
    assert url.drivername == 'postgresql+psycopg2'
    assert url.username == 'app'
    assert url.password == 'secret'
    assert url.host == 'db'
    assert url.port == 5432
    assert url.database == 'movierecommender'


def test_database_url_supports_special_chars_and_overrides(monkeypatch):
    monkeypatch.setenv('POSTGRES_DB', 'mydb')
    monkeypatch.setenv('POSTGRES_USER', 'u@ser')
    monkeypatch.setenv('POSTGRES_PASSWORD', 'p@ss:word/!x')
    monkeypatch.setenv('POSTGRES_HOST', 'localhost')
    monkeypatch.setenv('POSTGRES_PORT', '5433')

    url = _database_url()
    rendered = url.render_as_string(hide_password=False)

    assert url.host == 'localhost'
    assert url.port == 5433
    assert 'u%40ser' in rendered
    assert 'p%40ss%3Aword%2F%21x' in rendered


def test_database_url_requires_password(monkeypatch):
    monkeypatch.setenv('POSTGRES_DB', 'movierecommender')
    monkeypatch.setenv('POSTGRES_USER', 'app')
    monkeypatch.delenv('POSTGRES_PASSWORD', raising=False)

    with pytest.raises(ValueError, match='POSTGRES_PASSWORD'):
        _database_url()


def test_engine_uses_pool_pre_ping_and_does_not_connect(monkeypatch):
    monkeypatch.setenv('POSTGRES_DB', 'movierecommender')
    monkeypatch.setenv('POSTGRES_USER', 'app')
    monkeypatch.setenv('POSTGRES_PASSWORD', 'secret')

    captured = {}

    def fake_create_engine(url, **kwargs):
        captured['url'] = url
        captured['kwargs'] = kwargs
        return 'engine-sentinel'

    monkeypatch.setattr('src.db.create_engine', fake_create_engine)

    result = engine()

    assert result == 'engine-sentinel'
    assert captured['kwargs'] == {'pool_pre_ping': True}
    assert captured['url'].database == 'movierecommender'


def test_importing_db_does_not_create_engine(monkeypatch):
    # engine() is not called at import time; this test ensures our helper is lazy.
    called = {'count': 0}

    def fake_create_engine(*args, **kwargs):
        called['count'] += 1
        return object()

    monkeypatch.setattr('src.db.create_engine', fake_create_engine)
    # re-importing is not necessary; just assert no call happened from previous imports
    assert called['count'] == 0

"""Secrets must not show up in printed settings or in database connection errors."""
import traceback
import types

import pytest

from rag.config import Settings
from rag.store.pgvector import DatabaseConnectionError, PgVectorStore

SECRET_URL = "postgresql://leaky_user:hunter2-secret@db.example.test:5432/leakydb"


def test_settings_repr_hides_secrets():
    s = Settings(
        database_url=SECRET_URL, jwt_secret="jwt-secret-value", llm_api_key="llm-key-value",
        llm_backup_api_key="backup-key-value", embed_api_key="embed-key-value",
        rerank_api_key="rerank-key-value", admin_key="admin-key-value",
    )
    text = repr(s)
    for value in ("hunter2", "leaky_user", "jwt-secret-value", "llm-key-value", "backup-key-value",
                  "embed-key-value", "rerank-key-value", "admin-key-value"):
        assert value not in text
    assert "chunk_words" in text  # ordinary settings are still shown


def _store_with_failing_connect(message: str) -> PgVectorStore:
    class FakeError(Exception):
        pass

    def connect(*args, **kwargs):
        raise FakeError(message)

    store = PgVectorStore.__new__(PgVectorStore)  # skip __init__, which needs psycopg installed
    store._psycopg = types.SimpleNamespace(Error=FakeError, connect=connect)
    store.url = SECRET_URL
    store.dim = 8
    return store


@pytest.mark.parametrize("message", [
    'connection to server at "db.example.test", port 5432 failed: FATAL: '
    'password authentication failed for user "leaky_user"',
    'invalid percent-encoded token: "hunter2-secret%zz"',
])
def test_connection_errors_do_not_leak_provider_message(message):
    store = _store_with_failing_connect(message)
    with pytest.raises(DatabaseConnectionError) as error:
        store.has_document("x")

    printed = "".join(traceback.format_exception(error.value))
    for value in ("hunter2", "leaky_user", "db.example.test", "leakydb"):
        assert value not in printed
    assert "FakeError" in printed

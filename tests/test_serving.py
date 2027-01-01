"""API tests with a FAKE model: no GPU, no download, they run in about a second."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from slm_text2sql.prompts import SYSTEM_PROMPT
from slm_text2sql.serving.app import create_app
from slm_text2sql.serving.safety import is_read_only

SCHEMA = "CREATE TABLE users (id INT, name TEXT, age INT);"


class FakeGenerator:
    """Pretends to be the model: always returns the same text, and remembers the prompt."""

    def __init__(self, reply: str):
        self.reply = reply
        self.last_messages = None

    def generate(self, messages):
        self.last_messages = messages
        return SimpleNamespace(text=self.reply, latency_s=0.01)


def client_with(reply: str) -> tuple[TestClient, FakeGenerator]:
    fake = FakeGenerator(reply)
    return TestClient(create_app(generator=fake)), fake


def test_healthz():
    client, _ = client_with("SELECT 1;")
    with client:
        resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "model": "fake"}


def test_generate_returns_clean_sql_and_uses_training_prompt():
    client, fake = client_with("```sql\nSELECT name FROM users WHERE age > 30;\n```")
    with client:
        resp = client.post("/generate", json={"db_schema": SCHEMA, "question": "Who is over 30?"})

    assert resp.status_code == 200
    assert resp.json()["sql"] == "SELECT name FROM users WHERE age > 30;"  # fences removed
    # The model got the same prompt format as in training and eval
    assert fake.last_messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert SCHEMA in fake.last_messages[1]["content"]
    assert "Who is over 30?" in fake.last_messages[1]["content"]


@pytest.mark.parametrize("body", [
    {"db_schema": SCHEMA, "question": "   "},   # blank question
    {"db_schema": "", "question": "Who?"},      # empty schema
    {"question": "Who?"},                        # schema missing
])
def test_bad_requests_are_rejected(body):
    client, _ = client_with("SELECT 1;")
    with client:
        assert client.post("/generate", json=body).status_code == 422


def test_harmful_model_output_is_blocked():
    client, _ = client_with("DROP TABLE users;")
    with client:
        resp = client.post("/generate", json={"db_schema": SCHEMA, "question": "Delete everyone"})
    assert resp.status_code == 422


@pytest.mark.parametrize("sql,ok", [
    ("SELECT * FROM users;", True),
    ("WITH a AS (SELECT 1) SELECT * FROM a", True),
    ("SELECT update_date FROM logs", True),        # 'update' inside a column name is fine
    ("DELETE FROM users", False),
    ("SELECT 1; DROP TABLE users", False),           # sneaky second statement
    ("WITH a AS (SELECT 1) DELETE FROM users", False),
    ("PRAGMA table_info(users)", False),
])
def test_is_read_only(sql, ok):
    assert is_read_only(sql) is ok

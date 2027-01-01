"""vLLM client tests with a FAKE vLLM server (httpx.MockTransport): no GPU, no network."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from slm_text2sql.inference.vllm_client import ModelServerError, VLLMGenerator
from slm_text2sql.serving.app import create_app

MESSAGES = [{"role": "user", "content": "Schema: ...\n\nQuestion: how many users?"}]


def generator_with(handler) -> VLLMGenerator:
    gen = VLLMGenerator("http://vllm:8001", "text2sql", max_new_tokens=64, api_key="secret")
    gen.client = httpx.Client(base_url="http://vllm:8001", transport=httpx.MockTransport(handler),
                              headers=gen.client.headers)
    return gen


def test_sends_openai_request_and_reads_answer():
    seen = {}

    def fake_vllm(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "SELECT COUNT(*) FROM users;"}}]})

    result = generator_with(fake_vllm).generate(MESSAGES)

    assert result.text == "SELECT COUNT(*) FROM users;"
    assert result.latency_s >= 0
    assert seen["path"] == "/v1/chat/completions"
    assert seen["auth"] == "Bearer secret"
    assert seen["body"]["temperature"] == 0          # greedy, same as eval
    assert seen["body"]["max_tokens"] == 64
    assert seen["body"]["messages"] == MESSAGES      # our prompt is sent unchanged


def test_server_error_becomes_model_server_error():
    gen = generator_with(lambda request: httpx.Response(500, text="boom"))
    with pytest.raises(ModelServerError):
        gen.generate(MESSAGES)


def test_api_returns_503_when_vllm_is_down():
    gen = generator_with(lambda request: httpx.Response(503, text="overloaded"))
    with TestClient(create_app(generator=gen)) as client:
        resp = client.post("/generate", json={"db_schema": "CREATE TABLE t (a INT);", "question": "count?"})
    assert resp.status_code == 503


def test_vllm_is_not_serialized():
    assert VLLMGenerator.serial is False  # the API must not queue requests to vLLM

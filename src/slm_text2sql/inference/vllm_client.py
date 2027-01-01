"""Ask a vLLM server for the SQL, instead of running the model inside the API.

vLLM is the "professional kitchen": it runs on the GPU machine and answers many requests
at once. This class is the "phone" the API uses to call it. It has the SAME
`generate(messages)` as SQLGenerator, so the API doesn't care which one it uses.

vLLM speaks the OpenAI format (POST /v1/chat/completions). It applies the model's own chat
template to our messages, so the prompt is the same format as in training.
"""

import time

import httpx

from slm_text2sql.inference.types import Generation


class ModelServerError(Exception):
    """vLLM is down, too slow, or returned an error."""


class VLLMGenerator:
    # vLLM handles many requests at once, so the API must NOT queue them one by one.
    serial = False

    def __init__(
        self,
        base_url: str,
        model: str,
        max_new_tokens: int = 256,
        api_key: str | None = None,
        timeout_s: float = 60.0,
    ):
        self.model = model
        self.max_new_tokens = max_new_tokens
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        # One shared connection pool for all requests (reusing connections is faster).
        self.client = httpx.Client(
            base_url=base_url,
            headers=headers,
            timeout=timeout_s,
            limits=httpx.Limits(max_connections=100),
        )

    def generate(self, messages: list[dict[str, str]]) -> Generation:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,                  # greedy: same answer every time, like our eval
            "max_tokens": self.max_new_tokens,
        }
        start = time.perf_counter()
        try:
            resp = self.client.post("/v1/chat/completions", json=body)
            resp.raise_for_status()
        except httpx.HTTPError as err:
            raise ModelServerError(str(err)) from err
        latency = time.perf_counter() - start

        text = resp.json()["choices"][0]["message"]["content"]
        return Generation(text=text, latency_s=latency)

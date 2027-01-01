"""The web server: receives a schema + question, asks the model, returns the SQL.

Two ways to run it:
  1. Model inside the API (simple, one request at a time):
       SLM_MODEL=<model id or merged folder> uvicorn slm_text2sql.serving.app:app --port 8000
  2. API calls a separate vLLM server (production style, many requests at once):
       VLLM_URL=http://<vllm host>:8001 VLLM_MODEL=text2sql uvicorn slm_text2sql.serving.app:app --port 8000

Docs: open http://localhost:8000/docs in a browser (FastAPI builds a test page for free)
"""

import contextlib
import logging
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from slm_text2sql.eval.metrics import extract_sql
from slm_text2sql.inference.vllm_client import ModelServerError
from slm_text2sql.prompts import build_messages
from slm_text2sql.serving.safety import is_read_only
from slm_text2sql.serving.schemas import (
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
)

log = logging.getLogger(__name__)

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def load_generator():
    """Pick the engine from environment variables. Returns (generator, name for /healthz)."""
    max_new_tokens = int(os.environ.get("SLM_MAX_NEW_TOKENS", "256"))

    vllm_url = os.environ.get("VLLM_URL")
    if vllm_url:
        # Option 2: call vLLM over HTTP. No torch needed in this process.
        from slm_text2sql.inference.vllm_client import VLLMGenerator

        model = os.environ.get("VLLM_MODEL", "text2sql")   # the --served-model-name given to vLLM
        log.info("using vLLM at %s (model %s)", vllm_url, model)
        generator = VLLMGenerator(vllm_url, model, max_new_tokens, os.environ.get("VLLM_API_KEY"))
        return generator, f"vllm:{model}"

    # Option 1: load the model into this process.
    # Imported here, not at the top: it pulls in torch, which is slow and big.
    from slm_text2sql.inference.generator import SQLGenerator

    model = os.environ.get("SLM_MODEL", DEFAULT_MODEL)
    log.info("loading model %s", model)
    return SQLGenerator(model, max_new_tokens=max_new_tokens), model


def create_app(generator=None) -> FastAPI:
    """Build the app. Tests pass a fake generator; real serving picks one from env vars."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Runs ONCE when the server starts: set up the model a single time, not per request.
        if generator is None:
            app.state.generator, app.state.model_name = load_generator()
        else:
            app.state.generator, app.state.model_name = generator, "fake"
        yield  # the server now handles requests until it shuts down

    app = FastAPI(title="slm-text2sql", lifespan=lifespan)

    # Model inside the API: one GPU, one model, so only one request uses it at a time.
    # vLLM: no queue here. vLLM batches many requests together itself (that's the point).
    gpu_lock = threading.Lock()

    def turn_for(gen):
        if getattr(gen, "serial", True):
            return gpu_lock
        return contextlib.nullcontext()  # "a lock that doesn't lock"

    @app.get("/healthz", response_model=HealthResponse)
    def healthz() -> HealthResponse:
        # Kubernetes calls this to check the server is alive and ready.
        return HealthResponse(status="ok", model=app.state.model_name)

    @app.post("/generate", response_model=GenerateResponse)
    def generate(req: GenerateRequest) -> GenerateResponse:
        # 1. Same prompt format as training and eval: no drift between them.
        example = {"sql_context": req.db_schema, "sql_prompt": req.question}
        messages = build_messages(example)

        # 2. Ask the model (waiting for a turn only when the model lives in this process).
        gen = app.state.generator
        try:
            with turn_for(gen):
                result = gen.generate(messages)
        except ModelServerError as err:
            # vLLM is down or too slow: tell the caller clearly, don't crash.
            log.error("model server error: %s", err)
            raise HTTPException(status_code=503, detail="The model server is unavailable.") from err

        # 3. Clean it up (remove ``` fences if any), same as the eval does.
        sql = extract_sql(result.text)

        # 4. Safety: never return a query that could change or delete data.
        if not is_read_only(sql):
            log.warning("rejected non-read-only output: %r", sql[:200])
            raise HTTPException(status_code=422, detail="The model did not produce a read-only SELECT query.")

        return GenerateResponse(sql=sql, latency_s=result.latency_s)

    return app


# The object uvicorn looks for: `uvicorn slm_text2sql.serving.app:app`
app = create_app()

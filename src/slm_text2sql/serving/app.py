"""The web server: receives a schema + question, asks the model, returns the SQL.

Run:  SLM_MODEL=<model id or merged folder> uvicorn slm_text2sql.serving.app:app --port 8000
Docs: open http://localhost:8000/docs in a browser (FastAPI builds a test page for free)
"""

import logging
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from slm_text2sql.eval.metrics import extract_sql
from slm_text2sql.prompts import build_messages
from slm_text2sql.serving.safety import is_read_only
from slm_text2sql.serving.schemas import GenerateRequest, GenerateResponse, HealthResponse

log = logging.getLogger(__name__)

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def load_generator():
    # Imported here, not at the top: it pulls in torch, which is slow to load.
    # Tests use a fake model and never need it.
    from slm_text2sql.inference.generator import SQLGenerator

    model = os.environ.get("SLM_MODEL", DEFAULT_MODEL)             # e.g. the merged folder
    max_new_tokens = int(os.environ.get("SLM_MAX_NEW_TOKENS", "256"))
    log.info("loading model %s", model)
    return SQLGenerator(model, max_new_tokens=max_new_tokens)


def create_app(generator=None) -> FastAPI:
    """Build the app. Tests pass a fake generator; real serving loads the model."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Runs ONCE when the server starts: load the model a single time, not per request.
        app.state.generator = generator or load_generator()
        app.state.model_name = os.environ.get("SLM_MODEL", DEFAULT_MODEL) if generator is None else "fake"
        yield  # the server now handles requests until it shuts down

    app = FastAPI(title="slm-text2sql", lifespan=lifespan)

    # One GPU, one model: let only one request use it at a time, others wait their turn.
    # (This queue is exactly what vLLM removes later, by batching requests together.)
    gpu_lock = threading.Lock()

    @app.get("/healthz", response_model=HealthResponse)
    def healthz() -> HealthResponse:
        # Kubernetes calls this to check the server is alive and the model is loaded.
        return HealthResponse(status="ok", model=app.state.model_name)

    @app.post("/generate", response_model=GenerateResponse)
    def generate(req: GenerateRequest) -> GenerateResponse:
        # 1. Same prompt format as training and eval: no drift between them.
        example = {"sql_context": req.db_schema, "sql_prompt": req.question}
        messages = build_messages(example)

        # 2. Ask the model (one request at a time on the GPU).
        with gpu_lock:
            result = app.state.generator.generate(messages)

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

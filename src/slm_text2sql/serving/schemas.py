"""The shapes of what the API accepts and returns.

FastAPI checks every request against these. A bad request (e.g. an empty question)
is rejected with a clear error before it ever reaches the model.
"""

from pydantic import BaseModel, ConfigDict, Field


class GenerateRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)  # "  " counts as empty

    # The database description: CREATE TABLE statements (same as sql_context in training).
    # The max length stops someone from sending a huge text that would overload the model.
    db_schema: str = Field(min_length=1, max_length=20_000)
    question: str = Field(min_length=1, max_length=1_000)


class GenerateResponse(BaseModel):
    sql: str            # the query the model wrote
    latency_s: float    # how long the model took, in seconds


class HealthResponse(BaseModel):
    status: str         # "ok" when the model is loaded and ready
    model: str          # which model is being served

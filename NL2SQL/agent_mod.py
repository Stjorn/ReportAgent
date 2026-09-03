from __future__ import annotations

import asyncio
import logging
import os
import secrets
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Response, status
from pydantic import BaseModel, Field

from NL2SQL.agent import (
    clear_session,
    initialize_runtime,
    invoke,
    runtime_status,
)
from NL2SQL.config.settings import (
    SERVICE_API_KEY,
    SERVICE_HOST,
    SERVICE_PATH,
    SERVICE_PORT,
    SESSION_ID_MAX_LENGTH,
)
from NL2SQL.memory_store import normalize_session_id

LOGGER = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await asyncio.to_thread(initialize_runtime)
        app.state.ready = True
        app.state.startup_error = None
    except Exception as exc:
        app.state.ready = False
        app.state.startup_error = exc.__class__.__name__
        LOGGER.exception("NL2SQL runtime initialization failed")
    yield


app = FastAPI(title="ReportAgent NL2SQL Service", lifespan=lifespan)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=10000)
    session_id: str | None = Field(default=None, max_length=SESSION_ID_MAX_LENGTH)


class QueryResponse(BaseModel):
    output: str
    session_id: str


def _authorize(api_key: str | None) -> None:
    if SERVICE_API_KEY and not secrets.compare_digest(api_key or "", SERVICE_API_KEY):
        raise HTTPException(status_code=401, detail="invalid API key")


@app.get("/health")
def health(response: Response):
    ready = bool(getattr(app.state, "ready", False))
    details = runtime_status(check_database=ready)
    healthy = ready and details.get("database") != "error"
    response.status_code = (
        status.HTTP_200_OK if healthy else status.HTTP_503_SERVICE_UNAVAILABLE
    )
    return {
        "status": "ok" if healthy else "unavailable",
        "startup_error": getattr(app.state, "startup_error", None),
        **details,
    }


@app.post(SERVICE_PATH, response_model=QueryResponse)
def nl2sql(request: QueryRequest, x_api_key: str | None = Header(default=None)):
    _authorize(x_api_key)
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="query is empty")
    if not getattr(app.state, "ready", False):
        raise HTTPException(status_code=503, detail="NL2SQL runtime is not ready")
    try:
        session_id = normalize_session_id(request.session_id)
        output = invoke(query, session_id=session_id)
        LOGGER.info("NL2SQL request completed session=%s", session_id)
        return QueryResponse(output=output, session_id=session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except Exception as exc:
        LOGGER.exception("NL2SQL request failed")
        raise HTTPException(
            status_code=500,
            detail=f"Agent error: {exc.__class__.__name__}",
        ) from exc


@app.delete("/sessions/{session_id}", status_code=204)
def delete_session(session_id: str, x_api_key: str | None = Header(default=None)):
    _authorize(x_api_key)
    try:
        clear_session(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(status_code=204)


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
    uvicorn.run(
        "NL2SQL.agent_mod:app",
        host=SERVICE_HOST,
        port=SERVICE_PORT,
        reload=os.getenv("NL2SQL_RELOAD", "false").lower() == "true",
    )

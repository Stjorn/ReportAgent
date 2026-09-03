from __future__ import annotations

import asyncio
import logging
import secrets
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Response, status
from pydantic import BaseModel, Field

from NL2SQL.config.settings import SERVICE_API_KEY, SESSION_ID_MAX_LENGTH
from NL2SQL.finetune.native_agent import NativeNL2SQLAgent
from NL2SQL.memory_store import normalize_session_id

LOGGER = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.agent = None
    try:
        agent = NativeNL2SQLAgent()
        app.state.agent = agent
        await asyncio.to_thread(agent.client.models.list)
        app.state.ready = True
        app.state.startup_error = None
    except Exception as exc:
        app.state.ready = False
        app.state.startup_error = exc.__class__.__name__
        LOGGER.warning("Student model endpoint is not ready: %s", exc.__class__.__name__)
    yield


app = FastAPI(title="NL2SQL Student Service", lifespan=lifespan)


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
    response.status_code = status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE
    agent = getattr(app.state, "agent", None)
    return {
        "status": "ok" if ready else "unavailable",
        "backend": "native-tool-calling",
        "model": agent.model if agent else None,
        "startup_error": getattr(app.state, "startup_error", None),
    }


@app.post("/nl2sql", response_model=QueryResponse)
def nl2sql(request: QueryRequest, x_api_key: str | None = Header(default=None)):
    _authorize(x_api_key)
    if not getattr(app.state, "ready", False):
        raise HTTPException(status_code=503, detail="Student model endpoint is not ready")
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="query is empty")
    try:
        session_id = normalize_session_id(request.session_id)
        result = app.state.agent.invoke_detailed(query, session_id=session_id)
        return QueryResponse(output=str(result["output"]), session_id=session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except Exception as exc:
        LOGGER.exception("Student agent request failed")
        raise HTTPException(
            status_code=500,
            detail=f"Student agent error: {exc.__class__.__name__}",
        ) from exc

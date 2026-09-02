from __future__ import annotations

import logging
import traceback

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from NL2SQL.finetune.native_agent import NativeNL2SQLAgent


app = FastAPI(title="NL2SQL Student Service")
agent = NativeNL2SQLAgent()


class QueryRequest(BaseModel):
    query: str
    session_id: str | None = None


class QueryResponse(BaseModel):
    output: str


@app.get("/health")
async def health():
    return {"status": "ok", "backend": "native-tool-calling", "model": agent.model}


@app.post("/nl2sql", response_model=QueryResponse)
async def nl2sql(request: QueryRequest):
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="query is empty")
    try:
        result = agent.invoke_detailed(
            query, session_id=request.session_id or "default"
        )
        return QueryResponse(output=result["output"])
    except Exception as exc:
        logging.error("student agent failed:\n%s", traceback.format_exc())
        raise HTTPException(
            status_code=500,
            detail=f"Student agent error: {exc.__class__.__name__}: {str(exc)[:400]}",
        ) from exc

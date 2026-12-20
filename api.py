"""FastAPI service.

    uvicorn orderflow.api:app --reload
    curl -X POST localhost:8000/process -H 'content-type: application/json' \
         -d '{"email": "Subject: Order\n\nPlease cancel PO-48213 ..."}'
"""
from __future__ import annotations

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from . import __version__
from .pipeline import Pipeline, build_default_pipeline
from .schemas import ProcessResult


class EmailIn(BaseModel):
    email: str = Field(min_length=20, max_length=20_000)


def create_app(pipeline: Pipeline | None = None) -> FastAPI:
    app = FastAPI(title="OrderFlow AI", version=__version__)
    app.state.pipeline = pipeline

    def get_pipeline(request: Request) -> Pipeline:
        if request.app.state.pipeline is None:  # lazy load so importing the module is cheap
            try:
                request.app.state.pipeline = build_default_pipeline()
            except FileNotFoundError as err:
                raise HTTPException(status_code=503, detail=str(err)) from err
        return request.app.state.pipeline

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.post("/process", response_model=ProcessResult)
    def process(body: EmailIn, pipe: Pipeline = Depends(get_pipeline)) -> ProcessResult:
        return pipe.process(body.email)

    return app


app = create_app()

"""FastAPI application entry point."""

from fastapi import FastAPI

from docquery import __version__
from docquery.api.routes import router

app = FastAPI(
    title="docquery",
    description="RAG Document Q&A Engine with cited sources",
    version=__version__,
)

app.include_router(router, prefix="/api/v1")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("docquery.main:app", host="0.0.0.0", port=8000, reload=True)

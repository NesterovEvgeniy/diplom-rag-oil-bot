from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from src.web.routes.viewer import router as viewer_router


app = FastAPI(
    title="diplom rag oil bot viewer",
    version="0.1.0",
)
app.mount("/static", StaticFiles(directory="src/web/static"), name="static")
app.include_router(viewer_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


__all__ = ["app"]

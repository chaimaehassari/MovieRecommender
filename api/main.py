import os
from pathlib import Path

from fastapi import FastAPI

app = FastAPI(
    title="MovieRecommender API",
    version="1.0.1",
)

VERSION_FILE = Path(__file__).resolve().parent.parent / "VERSION"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/version")
def version():
    project_version = VERSION_FILE.read_text(encoding="utf-8-sig").strip()

    return {
        "version": project_version,
        "pod_name": os.getenv("HOSTNAME", "local"),
    }

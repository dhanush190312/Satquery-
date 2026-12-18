"""Vercel ASGI entrypoint for SatQuery AI."""

from pathlib import Path
import sys

from fastapi import FastAPI

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from satquery.api.app import create_app

app = FastAPI(
    title="SatQuery AI",
    version="0.1.0",
    description=(
        "Agentic vision-language assistant for satellite imagery. Upload one or two "
        "rasters, ask a question, get an evidence-grounded answer with an auditable trace."
    ),
)
create_app(app=app)

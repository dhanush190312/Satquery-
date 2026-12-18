"""Vercel ASGI entrypoint for SatQuery AI."""

from satquery.api.app import create_app

app = create_app()

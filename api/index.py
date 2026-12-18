"""Vercel ASGI entrypoint for SatQuery AI."""

from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from satquery.api.app import create_app

    app = create_app()
except Exception:
    _ERR = traceback.format_exc().encode("utf-8")

    async def app(scope, receive, send):  # type: ignore[misc]
        if scope["type"] != "http":
            return
        await send(
            {
                "type": "http.response.start",
                "status": 500,
                "headers": [(b"content-type", b"text/plain; charset=utf-8")],
            }
        )
        await send({"type": "http.response.body", "body": _ERR})

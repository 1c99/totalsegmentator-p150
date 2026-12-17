"""Request hardening for the ports' FastAPI servers: a body-size limit before parsing, and base64 decoding with a
byte limit. Needs fastapi (the ports' `server` extra)."""

from __future__ import annotations

import base64
import binascii
import json

from fastapi import HTTPException


def decode_base64(b64: str, max_bytes: int, field: str = "image") -> bytes:
    """400 for invalid base64 or an empty payload, 413 over `max_bytes` decoded bytes."""
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as e:
        raise HTTPException(400, f"{field}: not valid base64 ({e})") from None
    if not raw:
        raise HTTPException(400, f"{field}: empty")
    if len(raw) > max_bytes:
        raise HTTPException(413, f"{field}: {len(raw)} bytes, limit {max_bytes}")
    return raw


class BodyLimit:
    """ASGI middleware: 413 for a request body over `limit` bytes, by Content-Length or by counting the stream, so an
    oversized body is refused whether or not it declares its length."""

    def __init__(self, app, limit: int):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        limit = self.limit
        length = dict(scope["headers"]).get(b"content-length")
        if length is not None and int(length) > limit:
            return await self._reject(send, limit)
        seen = 0

        async def counted():
            nonlocal seen
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > limit:
                raise HTTPException(413, f"request body over {limit} bytes")
            return message

        await self.app(scope, counted, send)

    @staticmethod
    async def _reject(send, limit: int) -> None:
        body = json.dumps({"detail": f"request body over {limit} bytes"}).encode()
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})

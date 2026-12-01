import os
import time
import httpx
import yt_dlp
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

app = FastAPI(title="SSD Music Audio Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "HEAD", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["Content-Range", "Content-Length", "Accept-Ranges"],
)

# Cache leve em memória (20 min) para respostas rápidas de Range no Safari iOS
STREAM_CACHE: dict[str, tuple[str, str, dict, float]] = {}
CACHE_TTL_SEC = 1200


def extract_audio_info(video_id: str) -> tuple[str, str, dict]:
    now = time.time()
    cached = STREAM_CACHE.get(video_id)
    if cached and (now - cached[3]) < CACHE_TTL_SEC:
        return cached[0], cached[1], cached[2]

    ydl_opts = {
        "format": "bestaudio[ext=m4a]/bestaudio[acodec^=mp4a]/bestaudio/best",
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "extractor_args": {"youtube": {"player_client": ["ios", "android"]}},
    }
    if os.path.exists("cookies.txt"):
        ydl_opts["cookiefile"] = "cookies.txt"

    url = f"https://www.youtube.com/watch?v={video_id}"
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        stream_url = info.get("url")
        if not stream_url:
            raise RuntimeError("URL de áudio não encontrada")
        ext = info.get("ext", "m4a")
        mime = "audio/mp4" if ext in ("m4a", "mp4") else "audio/mpeg"
        headers = info.get("http_headers") or {}

    if len(STREAM_CACHE) > 250:
        STREAM_CACHE.clear()
    STREAM_CACHE[video_id] = (stream_url, mime, headers, now)
    return stream_url, mime, headers


@app.get("/health")
async def health():
    return {"status": "ok", "service": "ssd-music-audio"}


@app.get("/audio/{video_id}")
async def proxy_audio(video_id: str, request: Request):
    if not video_id or len(video_id) > 20:
        raise HTTPException(status_code=400, detail="ID inválido")

    try:
        stream_url, mime, ydl_headers = extract_audio_info(video_id)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Falha ao extrair áudio: {exc}")

    upstream_headers = {
        "User-Agent": ydl_headers.get("User-Agent", "Mozilla/5.0"),
        "Accept": "*/*",
    }
    if "range" in request.headers:
        upstream_headers["Range"] = request.headers["range"]

    client = httpx.AsyncClient(timeout=30.0, follow_redirects=True)
    req = client.build_request("GET", stream_url, headers=upstream_headers)
    r = await client.send(req, stream=True)

    if r.status_code not in (200, 206):
        await r.aclose()
        await client.aclose()
        STREAM_CACHE.pop(video_id, None)
        raise HTTPException(status_code=502, detail=f"Stream recusado ({r.status_code})")

    resp_headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "no-cache",
    }
    for h in ("content-length", "content-range"):
        if h in r.headers:
            resp_headers[h.title()] = r.headers[h]

    content_type = r.headers.get("content-type", mime)

    async def iter_chunks():
        try:
            async for chunk in r.aiter_bytes(chunk_size=65536):
                yield chunk
        finally:
            await r.aclose()
            await client.aclose()

    return StreamingResponse(
        iter_chunks(),
        status_code=r.status_code,
        media_type=content_type,
        headers=resp_headers,
    )

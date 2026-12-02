import asyncio
import os
import shutil
import time
from contextlib import asynccontextmanager

import httpx
import yt_dlp
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

STREAM_CACHE: dict[str, tuple[str, str, dict, float]] = {}
IN_FLIGHT: dict[str, asyncio.Task] = {}
EXTRACT_LOCK = asyncio.Semaphore(1)
CACHE_TTL_SEC = 1800

http_client: httpx.AsyncClient | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global http_client
    http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(20.0, connect=6.0),
        follow_redirects=True,
        limits=httpx.Limits(max_connections=40, max_keepalive_connections=15),
    )
    yield
    await http_client.aclose()


app = FastAPI(title="SSD Music Audio Server", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "HEAD", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["Content-Range", "Content-Length", "Accept-Ranges"],
)


def has_cookies_configured() -> bool:
    return (
        os.path.exists("/etc/secrets/cookies.txt")
        or os.path.exists("cookies.txt")
        or bool(os.environ.get("YOUTUBE_COOKIES", "").strip())
    )


def get_cookie_file() -> str | None:
    tmp_path = "/tmp/cookies.txt"
    if os.path.exists("/etc/secrets/cookies.txt"):
        shutil.copyfile("/etc/secrets/cookies.txt", tmp_path)
        return tmp_path
    if os.path.exists("cookies.txt"):
        shutil.copyfile("cookies.txt", tmp_path)
        return tmp_path
    env_cookies = os.environ.get("YOUTUBE_COOKIES", "").strip()
    if env_cookies:
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(env_cookies.replace("\\n", "\n"))
        return tmp_path
    return None


def extract_audio_sync(video_id: str) -> tuple[str, str, dict, str, list[dict]]:
    url = f"https://www.youtube.com/watch?v={video_id}"
    cookie_file = get_cookie_file()

    client_attempts = (
        ["tv", "mweb", "web"]
        if cookie_file
        else ["android_vr", "tv", "ios"]
    )

    attempts_log: list[dict] = []
    last_error = "Nenhum extrator retornou áudio"

    for client_name in client_attempts:
        t_start = time.time()
        yt_args: dict = {"player_client": [client_name]}
        if client_name in ("tv", "android_vr", "ios"):
            yt_args["player_skip"] = ["webpage"]

        ydl_opts = {
            "format": "140/bestaudio[ext=m4a]/bestaudio[acodec^=mp4a]/bestaudio",
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "skip_download": True,
            "cachedir": False,
            "source_address": "0.0.0.0",
            "socket_timeout": 5,
            "retries": 0,
            "extractor_retries": 0,
            "extractor_args": {"youtube": yt_args},
        }
        if cookie_file:
            ydl_opts["cookiefile"] = cookie_file

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                stream_url = info.get("url")
                if stream_url:
                    ext = info.get("ext", "m4a")
                    mime = "audio/mp4" if ext in ("m4a", "mp4") else "audio/mpeg"
                    headers = info.get("http_headers") or {}
                    attempts_log.append({
                        "client": client_name,
                        "ok": True,
                        "sec": round(time.time() - t_start, 2),
                    })
                    return stream_url, mime, headers, client_name, attempts_log
        except Exception as exc:
            last_error = str(exc)
            attempts_log.append({
                "client": client_name,
                "ok": False,
                "sec": round(time.time() - t_start, 2),
                "error": last_error[:180],
            })

    raise RuntimeError(f"{last_error} | attempts={attempts_log}")


async def get_audio_info(video_id: str) -> tuple[str, str, dict]:
    now = time.time()
    cached = STREAM_CACHE.get(video_id)
    if cached and (now - cached[3]) < CACHE_TTL_SEC:
        return cached[0], cached[1], cached[2]

    task = IN_FLIGHT.get(video_id)
    if task is None:
        async def _run():
            async with EXTRACT_LOCK:
                stream_url, mime, headers, _, _ = await asyncio.to_thread(extract_audio_sync, video_id)
                return stream_url, mime, headers

        task = asyncio.create_task(_run())
        IN_FLIGHT[video_id] = task
        try:
            stream_url, mime, headers = await task
            if len(STREAM_CACHE) > 250:
                STREAM_CACHE.clear()
            STREAM_CACHE[video_id] = (stream_url, mime, headers, time.time())
            return stream_url, mime, headers
        finally:
            IN_FLIGHT.pop(video_id, None)

    return await task


@app.api_route("/", methods=["GET", "HEAD"])
async def root():
    return {"status": "ok", "service": "ssd-music-audio"}


@app.api_route("/health", methods=["GET", "HEAD"])
async def health():
    return {"status": "ok", "service": "ssd-music-audio"}


@app.get("/debug/{video_id}")
async def debug_audio(video_id: str):
    t0 = time.time()
    try:
        async with EXTRACT_LOCK:
            _, mime, _, client_used, attempts = await asyncio.to_thread(extract_audio_sync, video_id)
        return {
            "ok": True,
            "seconds": round(time.time() - t0, 2),
            "client": client_used,
            "mime": mime,
            "has_cookies": has_cookies_configured(),
            "attempts": attempts,
        }
    except Exception as exc:
        return {
            "ok": False,
            "seconds": round(time.time() - t0, 2),
            "has_cookies": has_cookies_configured(),
            "error": str(exc),
        }


@app.get("/prepare/{video_id}")
async def prepare_audio(video_id: str):
    return {"ready": video_id in STREAM_CACHE}


@app.api_route("/audio/{video_id}", methods=["GET", "HEAD"])
async def proxy_audio(video_id: str, request: Request):
    if not video_id or len(video_id) > 20:
        raise HTTPException(status_code=400, detail="ID inválido")

    try:
        stream_url, mime, ydl_headers = await get_audio_info(video_id)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Falha ao extrair áudio: {exc}")

    upstream_headers = {
        "User-Agent": ydl_headers.get("User-Agent", "Mozilla/5.0"),
        "Accept": "*/*",
    }
    if "range" in request.headers:
        upstream_headers["Range"] = request.headers["range"]

    assert http_client is not None
    req = http_client.build_request("GET", stream_url, headers=upstream_headers)
    r = await http_client.send(req, stream=True)

    if r.status_code not in (200, 206):
        await r.aclose()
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

    if request.method == "HEAD":
        await r.aclose()
        return Response(status_code=r.status_code, media_type=content_type, headers=resp_headers)

    async def iter_chunks():
        try:
            async for chunk in r.aiter_bytes(chunk_size=65536):
                yield chunk
        finally:
            await r.aclose()

    return StreamingResponse(
        iter_chunks(),
        status_code=r.status_code,
        media_type=content_type,
        headers=resp_headers,
    )

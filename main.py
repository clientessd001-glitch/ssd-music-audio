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

STREAM_CACHE: dict[str, tuple[str, str, dict, float]] = {}
CACHE_TTL_SEC = 1200

PIPED_INSTANCES = [
    "https://pipedapi.kavin.rocks",
    "https://pipedapi.adminforge.de",
    "https://api.piped.private.coffee",
]


def get_cookie_file() -> str | None:
    if os.path.exists("/etc/secrets/cookies.txt"):
        return "/etc/secrets/cookies.txt"
    if os.path.exists("cookies.txt"):
        return "cookies.txt"
    env_cookies = os.environ.get("YOUTUBE_COOKIES", "").strip()
    if env_cookies:
        tmp_path = "/tmp/cookies.txt"
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(env_cookies.replace("\\n", "\n"))
        return tmp_path
    return None


def try_piped_fallback(video_id: str) -> tuple[str, str, dict] | None:
    for base in PIPED_INSTANCES:
        try:
            with httpx.Client(timeout=8.0) as c:
                res = c.get(f"{base}/streams/{video_id}")
                if res.status_code != 200:
                    continue
                streams = res.json().get("audioStreams") or []
                mp4_streams = [
                    s for s in streams
                    if "mp4" in str(s.get("mimeType", "")).lower() and s.get("url")
                ]
                chosen = sorted(
                    mp4_streams or [s for s in streams if s.get("url")],
                    key=lambda x: int(x.get("bitrate") or 0),
                    reverse=True,
                )
                if chosen:
                    mime = str(chosen[0].get("mimeType", "audio/mp4")).split(";")[0]
                    return chosen[0]["url"], mime, {}
        except Exception:
            continue
    return None


def extract_audio_info(video_id: str) -> tuple[str, str, dict]:
    now = time.time()
    cached = STREAM_CACHE.get(video_id)
    if cached and (now - cached[3]) < CACHE_TTL_SEC:
        return cached[0], cached[1], cached[2]

    url = f"https://www.youtube.com/watch?v={video_id}"
    cookie_file = get_cookie_file()
    client_attempts = (
        [["web", "mweb"], ["ios", "android"]]
        if cookie_file
        else [["android_vr", "tv_embedded"], ["ios", "android"]]
    )

    last_error = "Nenhum extrator retornou áudio"
    for clients in client_attempts:
        ydl_opts = {
            "format": "bestaudio[ext=m4a]/bestaudio[acodec^=mp4a]/bestaudio/best",
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "extractor_args": {"youtube": {"player_client": clients}},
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
                    if len(STREAM_CACHE) > 250:
                        STREAM_CACHE.clear()
                    STREAM_CACHE[video_id] = (stream_url, mime, headers, now)
                    return stream_url, mime, headers
        except Exception as exc:
            last_error = str(exc)

    piped = try_piped_fallback(video_id)
    if piped:
        if len(STREAM_CACHE) > 250:
            STREAM_CACHE.clear()
        STREAM_CACHE[video_id] = (piped[0], piped[1], piped[2], now)
        return piped

    raise RuntimeError(last_error)


@app.get("/")
@app.head("/")
async def root():
    return {"status": "ok", "service": "ssd-music-audio"}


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

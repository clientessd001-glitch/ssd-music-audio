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

try:
    import deno as deno_pkg
except Exception:
    deno_pkg = None

STREAM_CACHE: dict[str, tuple[str, str, dict, float]] = {}
IN_FLIGHT: dict[str, asyncio.Task] = {}
EXTRACT_LOCK = asyncio.Semaphore(1)
CACHE_TTL_SEC = 1800

# Memoriza o último provedor público que funcionou para responder mais rápido nas próximas faixas
LAST_GOOD_PROVIDER: tuple[str, str] | None = None

PIPED_INSTANCES = [
    "https://pipedapi.kavin.rocks",
    "https://pipedapi.adminforge.de",
    "https://api.piped.private.coffee",
    "https://pipedapi.darkness.services",
    "https://pipedapi.drgns.space",
]

INVIDIOUS_INSTANCES = [
    "https://inv.nadeko.net",
    "https://invidious.nerdvpn.de",
    "https://yewtu.be",
    "https://invidious.f5.si",
]

BROWSER_UA = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 18_3_2 like Mac OS X) "
    "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.3 Mobile/15E148 Safari/604.1"
)

http_client: httpx.AsyncClient | None = None


class ExtractionError(RuntimeError):
    def __init__(self, message: str, attempts: list[dict]):
        super().__init__(message)
        self.attempts = attempts


class CaptureLogger:
    def __init__(self):
        self.warnings: list[str] = []

    def debug(self, msg: str):
        pass

    def warning(self, msg: str):
        if len(self.warnings) < 5:
            self.warnings.append(str(msg)[:180])

    def error(self, msg: str):
        if len(self.warnings) < 5:
            self.warnings.append(f"ERR: {str(msg)[:170]}")


@asynccontextmanager
async def lifespan(_: FastAPI):
    global http_client
    http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(20.0, connect=8.0),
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


def get_deno_path() -> str | None:
    if deno_pkg is not None:
        try:
            bin_path = deno_pkg.find_deno_bin()
            if bin_path and os.path.exists(bin_path):
                return bin_path
        except Exception:
            pass
    return shutil.which("deno")


def has_cookies_configured() -> bool:
    return (
        os.path.exists("/etc/secrets/cookies.txt")
        or os.path.exists("cookies.txt")
        or bool(os.environ.get("YOUTUBE_COOKIES", "").strip())
        or bool(os.environ.get("COOKIES_TXT", "").strip())
    )


def get_cookie_file() -> str | None:
    tmp_path = "/tmp/cookies.txt"
    if os.path.exists("/etc/secrets/cookies.txt"):
        shutil.copyfile("/etc/secrets/cookies.txt", tmp_path)
        return tmp_path
    if os.path.exists("cookies.txt"):
        shutil.copyfile("cookies.txt", tmp_path)
        return tmp_path
    env_cookies = (
        os.environ.get("YOUTUBE_COOKIES", "").strip()
        or os.environ.get("COOKIES_TXT", "").strip()
    )
    if env_cookies:
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(env_cookies.replace("\\n", "\n").replace("\r\n", "\n") + "\n")
        return tmp_path
    return None


def is_direct_http_url(url: str | None, protocol: str = "") -> bool:
    if not url:
        return False
    low_url = url.lower()
    low_proto = (protocol or "").lower()
    if low_proto and low_proto not in ("https", "http"):
        return False
    if ".m3u8" in low_url or "/manifest/" in low_url:
        return False
    return low_url.startswith(("https://", "http://"))


async def probe_stream_ok(stream_url: str, headers: dict) -> bool:
    assert http_client is not None
    try:
        r = await http_client.get(
            stream_url,
            headers={
                "User-Agent": headers.get("User-Agent", BROWSER_UA),
                "Range": "bytes=0-511",
            },
            timeout=httpx.Timeout(5.0, connect=3.5),
        )
        return r.status_code in (200, 206)
    except Exception:
        return False


async def try_piped_instance(base_url: str, video_id: str, attempts_log: list[dict]) -> tuple[str, str, dict, str] | None:
    assert http_client is not None
    t_start = time.time()
    host = base_url.replace("https://", "")
    label = f"piped:{host}"
    try:
        res = await http_client.get(
            f"{base_url}/streams/{video_id}",
            headers={"User-Agent": BROWSER_UA, "Accept": "application/json"},
            timeout=httpx.Timeout(5.5, connect=3.5),
        )
        if res.status_code != 200:
            attempts_log.append({
                "client": label,
                "ok": False,
                "sec": round(time.time() - t_start, 2),
                "error": f"HTTP {res.status_code}",
            })
            return None

        data = res.json()
        streams = data.get("audioStreams") or []
        valid = [s for s in streams if is_direct_http_url(s.get("url"))]
        if not valid:
            attempts_log.append({
                "client": label,
                "ok": False,
                "sec": round(time.time() - t_start, 2),
                "error": str(data.get("message") or data.get("error") or "Sem audioStreams")[:140],
            })
            return None

        # Prioriza audio/mp4 (AAC/M4A) para compatibilidade total no iOS/Safari
        m4a = [s for s in valid if "mp4" in str(s.get("mimeType", "")).lower()]
        chosen = sorted(
            m4a or valid,
            key=lambda x: int(x.get("bitrate") or 0),
            reverse=True,
        )[0]

        stream_url = chosen["url"]
        mime = str(chosen.get("mimeType") or "audio/mp4").split(";")[0]
        headers = {"User-Agent": BROWSER_UA}

        if not await probe_stream_ok(stream_url, headers):
            attempts_log.append({
                "client": label,
                "ok": False,
                "sec": round(time.time() - t_start, 2),
                "error": "Stream recusado no probe (403/timeout)",
            })
            return None

        attempts_log.append({
            "client": label,
            "ok": True,
            "sec": round(time.time() - t_start, 2),
            "mime": mime,
        })
        return stream_url, mime, headers, label
    except Exception as exc:
        attempts_log.append({
            "client": label,
            "ok": False,
            "sec": round(time.time() - t_start, 2),
            "error": f"{type(exc).__name__}: {str(exc)[:120]}",
        })
        return None


async def try_invidious_instance(base_url: str, video_id: str, attempts_log: list[dict]) -> tuple[str, str, dict, str] | None:
    assert http_client is not None
    t_start = time.time()
    host = base_url.replace("https://", "")
    label = f"invidious:{host}"
    try:
        res = await http_client.get(
            f"{base_url}/api/v1/videos/{video_id}?local=true",
            headers={"User-Agent": BROWSER_UA, "Accept": "application/json"},
            timeout=httpx.Timeout(5.5, connect=3.5),
        )
        if res.status_code != 200:
            attempts_log.append({
                "client": label,
                "ok": False,
                "sec": round(time.time() - t_start, 2),
                "error": f"HTTP {res.status_code}",
            })
            return None

        data = res.json()
        adaptive = data.get("adaptiveFormats") or []
        progressive = data.get("formatStreams") or []

        def normalize_url(u: str | None) -> str | None:
            if not u:
                return None
            if u.startswith("/"):
                return f"{base_url}{u}"
            return u

        candidates: list[tuple[int, str, str]] = []
        for f in adaptive:
            t = str(f.get("type") or "").lower()
            u = normalize_url(f.get("url"))
            if t.startswith("audio/") and is_direct_http_url(u):
                prio = 3 if "audio/mp4" in t else 1
                mime = t.split(";")[0]
                candidates.append((prio * 1000000 + int(f.get("bitrate") or 0), u, mime))

        for f in progressive:
            t = str(f.get("type") or "").lower()
            u = normalize_url(f.get("url"))
            if "video/mp4" in t and is_direct_http_url(u):
                prio = 2
                mime = "video/mp4"
                candidates.append((prio * 1000000, u, mime))

        if not candidates:
            attempts_log.append({
                "client": label,
                "ok": False,
                "sec": round(time.time() - t_start, 2),
                "error": str(data.get("error") or "Sem formatos de áudio")[:140],
            })
            return None

        candidates.sort(key=lambda x: x[0], reverse=True)
        _, stream_url, mime = candidates[0]
        headers = {"User-Agent": BROWSER_UA}

        if not await probe_stream_ok(stream_url, headers):
            attempts_log.append({
                "client": label,
                "ok": False,
                "sec": round(time.time() - t_start, 2),
                "error": "Stream recusado no probe (403/timeout)",
            })
            return None

        attempts_log.append({
            "client": label,
            "ok": True,
            "sec": round(time.time() - t_start, 2),
            "mime": mime,
        })
        return stream_url, mime, headers, label
    except Exception as exc:
        attempts_log.append({
            "client": label,
            "ok": False,
            "sec": round(time.time() - t_start, 2),
            "error": f"{type(exc).__name__}: {str(exc)[:120]}",
        })
        return None


async def try_public_providers(video_id: str, attempts_log: list[dict]) -> tuple[str, str, dict, str] | None:
    global LAST_GOOD_PROVIDER
    providers: list[tuple[str, str]] = []
    if LAST_GOOD_PROVIDER:
        providers.append(LAST_GOOD_PROVIDER)

    for url in PIPED_INSTANCES:
        item = ("piped", url)
        if item not in providers:
            providers.append(item)

    for url in INVIDIOUS_INSTANCES:
        item = ("invidious", url)
        if item not in providers:
            providers.append(item)

    for kind, base_url in providers:
        if kind == "piped":
            res = await try_piped_instance(base_url, video_id, attempts_log)
        else:
            res = await try_invidious_instance(base_url, video_id, attempts_log)
        if res:
            LAST_GOOD_PROVIDER = (kind, base_url)
            return res

    return None


def pick_best_direct_audio(info: dict) -> tuple[str, str, dict, str] | None:
    base_headers = info.get("http_headers") or {}
    formats = info.get("formats") or []

    direct_formats = []
    for f in formats:
        url = f.get("url")
        proto = str(f.get("protocol") or "")
        ext = str(f.get("ext") or "").lower()
        acodec = str(f.get("acodec") or "none").lower()
        if ext == "mhtml" or acodec == "none":
            continue
        if is_direct_http_url(url, proto):
            direct_formats.append(f)

    m4a_audio = [
        f for f in direct_formats
        if str(f.get("vcodec") or "none").lower() == "none"
        and (
            str(f.get("ext") or "").lower() in ("m4a", "mp4")
            or str(f.get("acodec") or "").lower().startswith("mp4a")
            or str(f.get("format_id") or "") in ("140", "139", "141")
        )
    ]
    if m4a_audio:
        m4a_audio.sort(
            key=lambda x: (
                1 if str(x.get("format_id") or "") == "140" else 0,
                float(x.get("abr") or x.get("tbr") or 0),
            ),
            reverse=True,
        )
        best = m4a_audio[0]
        return (
            best["url"],
            "audio/mp4",
            best.get("http_headers") or base_headers,
            f"id:{best.get('format_id')}/m4a",
        )

    mp4_prog = [
        f for f in direct_formats
        if str(f.get("ext") or "").lower() == "mp4"
        and str(f.get("acodec") or "none").lower() != "none"
    ]
    if mp4_prog:
        mp4_prog.sort(
            key=lambda x: (
                1 if str(x.get("format_id") or "") == "18" else 0,
                -(int(x.get("height") or 9999)),
                float(x.get("abr") or x.get("tbr") or 0),
            ),
            reverse=True,
        )
        best = mp4_prog[0]
        return (
            best["url"],
            "video/mp4",
            best.get("http_headers") or base_headers,
            f"id:{best.get('format_id')}/mp4",
        )

    other_audio = [
        f for f in direct_formats
        if str(f.get("vcodec") or "none").lower() == "none"
    ]
    if other_audio:
        other_audio.sort(
            key=lambda x: float(x.get("abr") or x.get("tbr") or 0),
            reverse=True,
        )
        best = other_audio[0]
        ext = str(best.get("ext") or "").lower()
        mime = "audio/webm" if ext == "webm" else "audio/mpeg"
        return (
            best["url"],
            mime,
            best.get("http_headers") or base_headers,
            f"id:{best.get('format_id')}/{ext or 'audio'}",
        )

    top_url = info.get("url")
    if is_direct_http_url(top_url, str(info.get("protocol") or "")):
        ext = str(info.get("ext") or "m4a").lower()
        mime = "audio/mp4" if ext == "m4a" else ("video/mp4" if ext == "mp4" else "audio/mpeg")
        return top_url, mime, base_headers, f"id:{info.get('format_id')}/{ext}"

    return None


def extract_ytdlp_sync(video_id: str, attempts_log: list[dict]) -> tuple[str, str, dict, str]:
    url = f"https://www.youtube.com/watch?v={video_id}"
    cookie_file = get_cookie_file()
    deno_path = get_deno_path()
    js_runtimes = {"deno": {"path": deno_path}} if deno_path else {"deno": {}}

    client_attempts = [("web", True), ("tv", True)] if cookie_file else [("android_vr", False), ("web", False)]
    last_error = "Nenhum extrator retornou áudio direto"

    for client_name, use_cookies in client_attempts:
        t_start = time.time()
        label = f"ytdlp_{client_name}" + ("_ck" if use_cookies else "")
        logger = CaptureLogger()
        yt_args: dict = {"player_client": [client_name]}
        if client_name == "android_vr":
            yt_args["player_skip"] = ["webpage"]

        ydl_opts = {
            "format": "140/139/bestaudio[ext=m4a]/bestaudio[acodec^=mp4a]/18/best[ext=mp4]/bestaudio/best",
            "ignore_no_formats_error": True,
            "quiet": True,
            "no_warnings": False,
            "logger": logger,
            "noplaylist": True,
            "skip_download": True,
            "cachedir": False,
            "socket_timeout": 10,
            "retries": 0,
            "extractor_retries": 0,
            "js_runtimes": js_runtimes,
            "extractor_args": {"youtube": yt_args},
        }
        if use_cookies and cookie_file:
            ydl_opts["cookiefile"] = cookie_file

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if info:
                    picked = pick_best_direct_audio(info)
                    if picked:
                        stream_url, mime, headers, fmt_label = picked
                        attempts_log.append({
                            "client": label,
                            "ok": True,
                            "sec": round(time.time() - t_start, 2),
                            "format": fmt_label,
                        })
                        return stream_url, mime, headers, label

                    last_error = f"Sem stream direto em {label}"
                    entry = {
                        "client": label,
                        "ok": False,
                        "sec": round(time.time() - t_start, 2),
                        "error": last_error,
                    }
                    if logger.warnings:
                        entry["warnings"] = logger.warnings
                    attempts_log.append(entry)
        except Exception as exc:
            last_error = str(exc)
            entry = {
                "client": label,
                "ok": False,
                "sec": round(time.time() - t_start, 2),
                "error": last_error[:180],
            }
            if logger.warnings:
                entry["warnings"] = logger.warnings
            attempts_log.append(entry)

    raise ExtractionError(last_error, attempts_log)


async def extract_audio_best(video_id: str) -> tuple[str, str, dict, str, list[dict]]:
    attempts_log: list[dict] = []

    # 1. Primeiro tenta instâncias públicas (Piped / Invidious) — leve e fora do IP do Render
    pub = await try_public_providers(video_id, attempts_log)
    if pub:
        return pub[0], pub[1], pub[2], pub[3], attempts_log

    # 2. Fallback final: yt-dlp + Deno + cookies
    async with EXTRACT_LOCK:
        stream_url, mime, headers, source = await asyncio.to_thread(
            extract_ytdlp_sync, video_id, attempts_log
        )
        return stream_url, mime, headers, source, attempts_log


async def get_audio_info(video_id: str, force_refresh: bool = False) -> tuple[str, str, dict]:
    now = time.time()
    if not force_refresh:
        cached = STREAM_CACHE.get(video_id)
        if cached and (now - cached[3]) < CACHE_TTL_SEC:
            return cached[0], cached[1], cached[2]
    else:
        STREAM_CACHE.pop(video_id, None)

    task = IN_FLIGHT.get(video_id)
    if task is None:
        async def _run():
            stream_url, mime, headers, _, _ = await extract_audio_best(video_id)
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
    return {
        "status": "ok",
        "service": "ssd-music-audio",
        "engine": "piped+invidious+ytdlp",
        "last_good_provider": LAST_GOOD_PROVIDER[1] if LAST_GOOD_PROVIDER else None,
        "yt_dlp_version": yt_dlp.version.__version__,
        "has_deno": bool(get_deno_path()),
    }


@app.api_route("/health", methods=["GET", "HEAD"])
async def health():
    return {"status": "ok", "service": "ssd-music-audio"}


@app.get("/debug/{video_id}")
async def debug_audio(video_id: str):
    t0 = time.time()
    deno_path = get_deno_path()
    try:
        stream_url, mime, ydl_headers, source, attempts = await extract_audio_best(video_id)
        assert http_client is not None
        probe = await http_client.get(
            stream_url,
            headers={
                "User-Agent": ydl_headers.get("User-Agent", BROWSER_UA),
                "Range": "bytes=0-1023",
            },
            timeout=httpx.Timeout(10.0, connect=6.0),
        )
        return {
            "ok": probe.status_code in (200, 206),
            "seconds": round(time.time() - t0, 2),
            "source": source,
            "mime": mime,
            "stream_status": probe.status_code,
            "has_cookies": has_cookies_configured(),
            "has_deno": bool(deno_path),
            "yt_dlp_version": yt_dlp.version.__version__,
            "attempts": attempts,
        }
    except ExtractionError as exc:
        return {
            "ok": False,
            "seconds": round(time.time() - t0, 2),
            "has_cookies": has_cookies_configured(),
            "has_deno": bool(deno_path),
            "yt_dlp_version": yt_dlp.version.__version__,
            "error": str(exc)[:300],
            "attempts": exc.attempts,
        }
    except Exception as exc:
        return {
            "ok": False,
            "seconds": round(time.time() - t0, 2),
            "has_cookies": has_cookies_configured(),
            "has_deno": bool(deno_path),
            "yt_dlp_version": yt_dlp.version.__version__,
            "error": str(exc)[:300],
        }


@app.get("/prepare/{video_id}")
async def prepare_audio(video_id: str):
    if not video_id or len(video_id) > 20:
        return {"ready": False}

    cached = STREAM_CACHE.get(video_id)
    if cached and (time.time() - cached[3]) < CACHE_TTL_SEC:
        return {"ready": True}

    if len(IN_FLIGHT) == 0:
        async def _preload():
            try:
                await get_audio_info(video_id)
            except Exception:
                pass

        asyncio.create_task(_preload())
        return {"ready": False, "queued": True}

    return {"ready": False, "queued": False}


@app.api_route("/audio/{video_id}", methods=["GET", "HEAD"])
async def proxy_audio(video_id: str, request: Request):
    if not video_id or len(video_id) > 20:
        raise HTTPException(status_code=400, detail="ID inválido")

    assert http_client is not None
    was_cached = video_id in STREAM_CACHE

    async def open_upstream(force_refresh: bool):
        stream_url, mime, ydl_headers = await get_audio_info(video_id, force_refresh=force_refresh)
        upstream_headers = {
            "User-Agent": ydl_headers.get("User-Agent", BROWSER_UA),
            "Accept": "*/*",
        }
        if "range" in request.headers:
            upstream_headers["Range"] = request.headers["range"]
        req = http_client.build_request("GET", stream_url, headers=upstream_headers)
        resp = await http_client.send(req, stream=True)
        return resp, mime

    try:
        r, mime = await open_upstream(force_refresh=False)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Falha ao extrair áudio: {exc}")

    if r.status_code not in (200, 206) and was_cached:
        await r.aclose()
        try:
            r, mime = await open_upstream(force_refresh=True)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Falha ao renovar áudio: {exc}")

    if r.status_code not in (200, 206):
        status_code = r.status_code
        await r.aclose()
        STREAM_CACHE.pop(video_id, None)
        raise HTTPException(status_code=502, detail=f"Stream recusado ({status_code})")

    resp_headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "no-cache",
    }
    for h in ("content-length", "content-range"):
        if h in r.headers:
            resp_headers[h.title()] = r.headers[h]

    content_type = r.headers.get("content-type") or mime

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

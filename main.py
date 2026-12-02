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

INNERTUBE_URL = "https://www.youtube.com/youtubei/v1/player?prettyPrint=false"

INNERTUBE_CLIENTS = [
    {
        "name": "innertube_android_vr",
        "headers": {
            "Content-Type": "application/json",
            "User-Agent": "com.google.android.apps.youtube.vr.oculus/1.60.19 (Linux; U; Android 12L; eureka-user Build/SQ3A.220605.009.A1) gzip",
            "X-YouTube-Client-Name": "28",
            "X-YouTube-Client-Version": "1.60.19",
        },
        "client_body": {
            "clientName": "ANDROID_VR",
            "clientVersion": "1.60.19",
            "androidSdkVersion": 32,
            "hl": "pt",
            "gl": "BR",
        },
    },
    {
        "name": "innertube_ios",
        "headers": {
            "Content-Type": "application/json",
            "User-Agent": "com.google.ios.youtube/20.10.4 (iPhone16,2; U; CPU iOS 18_3_2 like Mac OS X;)",
            "X-YouTube-Client-Name": "5",
            "X-YouTube-Client-Version": "20.10.4",
        },
        "client_body": {
            "clientName": "IOS",
            "clientVersion": "20.10.4",
            "deviceMake": "Apple",
            "deviceModel": "iPhone16,2",
            "osName": "iPhone",
            "osVersion": "18.3.2.22D82",
            "hl": "pt",
            "gl": "BR",
        },
    },
]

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

    # 1. Prioridade máxima: áudio puro M4A/AAC (ideal para iOS/Safari)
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

    # 2. Segunda opção (compatível com iOS/Safari): MP4 progressivo com AAC (ex: itag 18)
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

    # 3. Terceira opção: áudio puro WebM/Opus (Chrome/Firefox/Android)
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

    # 4. Fallback: URL direta no objeto principal
    top_url = info.get("url")
    if is_direct_http_url(top_url, str(info.get("protocol") or "")):
        ext = str(info.get("ext") or "m4a").lower()
        mime = "audio/mp4" if ext == "m4a" else ("video/mp4" if ext == "mp4" else "audio/mpeg")
        return top_url, mime, base_headers, f"id:{info.get('format_id')}/{ext}"

    return None


async def try_innertube_direct(video_id: str, attempts_log: list[dict]) -> tuple[str, str, dict, str] | None:
    assert http_client is not None
    for cfg in INNERTUBE_CLIENTS:
        t_start = time.time()
        payload = {
            "videoId": video_id,
            "context": {"client": cfg["client_body"]},
            "contentCheckOk": True,
            "racyCheckOk": True,
        }
        try:
            res = await http_client.post(
                INNERTUBE_URL,
                json=payload,
                headers=cfg["headers"],
                timeout=httpx.Timeout(6.0, connect=4.0),
            )
            if res.status_code != 200:
                attempts_log.append({
                    "client": cfg["name"],
                    "ok": False,
                    "sec": round(time.time() - t_start, 2),
                    "error": f"HTTP {res.status_code}",
                })
                continue

            data = res.json()
            playability = data.get("playabilityStatus") or {}
            status = playability.get("status")
            streaming = data.get("streamingData") or {}
            adaptive = streaming.get("adaptiveFormats") or []
            progressive = streaming.get("formats") or []

            audio_formats = [
                f for f in adaptive
                if str(f.get("mimeType", "")).startswith("audio/") and is_direct_http_url(f.get("url"))
            ]
            mp4_audio = [
                f for f in audio_formats
                if "audio/mp4" in str(f.get("mimeType", "")).lower()
            ]
            chosen_list = sorted(
                mp4_audio or audio_formats,
                key=lambda x: (1 if x.get("itag") == 140 else 0, int(x.get("bitrate") or 0)),
                reverse=True,
            )

            if not chosen_list:
                prog_mp4 = [
                    f for f in progressive
                    if "video/mp4" in str(f.get("mimeType", "")).lower() and is_direct_http_url(f.get("url"))
                ]
                chosen_list = sorted(
                    prog_mp4,
                    key=lambda x: (1 if x.get("itag") == 18 else 0, -(int(x.get("height") or 9999))),
                    reverse=True,
                )

            if chosen_list:
                best = chosen_list[0]
                mime = str(best.get("mimeType", "audio/mp4")).split(";")[0]
                headers = {"User-Agent": cfg["headers"]["User-Agent"]}
                attempts_log.append({
                    "client": cfg["name"],
                    "ok": True,
                    "sec": round(time.time() - t_start, 2),
                    "itag": best.get("itag"),
                })
                return best["url"], mime, headers, cfg["name"]

            reason = playability.get("reason") or status or "Sem URL direta de áudio"
            attempts_log.append({
                "client": cfg["name"],
                "ok": False,
                "sec": round(time.time() - t_start, 2),
                "error": str(reason)[:160],
            })
        except Exception as exc:
            attempts_log.append({
                "client": cfg["name"],
                "ok": False,
                "sec": round(time.time() - t_start, 2),
                "error": f"{type(exc).__name__}: {str(exc)[:140]}",
            })
    return None


def extract_ytdlp_sync(video_id: str, attempts_log: list[dict]) -> tuple[str, str, dict, str]:
    url = f"https://www.youtube.com/watch?v={video_id}"
    cookie_file = get_cookie_file()
    deno_path = get_deno_path()
    js_runtimes = {"deno": {"path": deno_path}} if deno_path else {"deno": {}}

    # Com cookies, prioriza os clientes autenticados + EJS via Deno
    if cookie_file:
        client_attempts = [
            ("web", True),
            ("tv", True),
            ("mweb", True),
            ("android_vr", False),
        ]
    else:
        client_attempts = [
            ("android_vr", False),
            ("web", False),
            ("tv", False),
        ]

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
            "socket_timeout": 12,
            "retries": 1,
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

                    avail = [
                        f"{f.get('format_id')}:{f.get('ext')}:{f.get('protocol')}"
                        for f in (info.get("formats") or [])[:8]
                    ]
                    last_error = f"Sem stream direto em {label} (disponíveis: {avail})"
                    entry = {
                        "client": label,
                        "ok": False,
                        "sec": round(time.time() - t_start, 2),
                        "error": last_error[:180],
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

    # Se não houver cookies configurados, tenta Innertube direto primeiro
    if not has_cookies_configured():
        direct = await try_innertube_direct(video_id, attempts_log)
        if direct:
            return direct[0], direct[1], direct[2], direct[3], attempts_log

    # Extração via yt-dlp com Deno (EJS) e cookies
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
        "engine": "ytdlp+deno",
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
                "User-Agent": ydl_headers.get("User-Agent", "Mozilla/5.0"),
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
            "User-Agent": ydl_headers.get("User-Agent", "Mozilla/5.0"),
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

    # Se o link do cache expirou (403/410), renova automaticamente uma vez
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

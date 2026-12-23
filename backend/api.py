"""Local-only FastAPI endpoints. All mutation and publication uses the same process lock."""

import logging
import re
import shutil
import subprocess
from contextlib import asynccontextmanager
from typing import Literal
from urllib.parse import urlsplit
import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
from backend.common import CFG, PROPAINTER_DECODER, ROOT, STORE, pic, read, write
from backend import jobs
from processing.media import image
from processing.preprocessing import PreprocessingMethod, preprocess


class StatusAccessFilter(logging.Filter):
    def filter(self, record):
        args = record.args
        if isinstance(args, tuple) and len(args) == 5:
            _, method, path, _, status = args
            if method == "GET" and status == 200 and re.fullmatch(r"/api/(?:device|sessions/[a-f0-9]{32})", path):
                return False
        return True


@asynccontextmanager
async def lifecycle(app):
    import portalocker

    STORE.mkdir(parents=True, exist_ok=True)
    with portalocker.Lock(str(STORE / "studio.lock"), timeout=0):
        jobs.recover()
        access = logging.getLogger("uvicorn.access")
        quiet_status = StatusAccessFilter()
        access.addFilter(quiet_status)
        try:
            yield
        finally:
            access.removeFilter(quiet_status)
            jobs.cancel()


app = FastAPI(title="VisionErase AI Studio", lifespan=lifecycle, docs_url=None, redoc_url=None)
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"],
)


@app.middleware("http")
async def local_origin(req: Request, call_next):
    origin = req.headers.get("origin")
    if (
        req.method not in ("GET", "HEAD")
        and origin
        and urlsplit(origin).netloc != req.headers.get("host")
    ):
        return JSONResponse({"detail": "Origine externe refusée."}, status_code=403)
    if (
        req.url.path == "/api/sessions"
        and int(req.headers.get("content-length") or 0)
        > (CFG["max_upload_mib"] + 1) * 2**20
    ):
        return JSONResponse({"detail": "Import trop volumineux."}, status_code=413)
    return await call_next(req)


class Edit(BaseModel):
    contour: Literal["auto", "large", "small"] = "auto"
    preprocessing: PreprocessingMethod | None = None
    frame: int = Field(ge=0)
    points: list[tuple[int, int, Literal[0, 1]]] = Field(
        default_factory=list, max_length=128
    )
    brush: list[tuple[int, int, Literal[0, 1], int]] = Field(
        default_factory=list, max_length=12000
    )
    append: bool = False
    absent: bool = False


class Render(BaseModel):
    mode: Literal["fast", "quality", "quality_extended"] = "fast"
    engine: Literal["neighbors", "propainter", "propainter_finetuned", "reference"] = "propainter"
    reference_frame: int | None = Field(default=None, ge=0)
    method: Literal["raw", "fixed", "adaptive"] = "raw"
    fixed: int = Field(default=3, ge=0, le=12)
    max_radius: int = Field(default=5, ge=0, le=12)
    erosion: int = Field(default=0, ge=0, le=4)
    native: bool = True
    refine: bool = False


def resolve(sid):
    if (
        not re.fullmatch("[a-f0-9]{32}", sid)
        or not (STORE / sid / "state.json").exists()
    ):
        raise HTTPException(404, "Session introuvable.")
    return STORE / sid


def state_of(session, idle=False):
    s = read(session / "state.json")
    if idle and s["busy"]:
        raise HTTPException(409, "Attendre la tâche en cours ou l’annuler.")
    return s


def require(condition, msg):
    if not condition:
        raise HTTPException(409, msg)


def media_for(session, s):
    require(s.get("media"), "Import en attente.")
    media = session / s["media"]
    return media, read(media / "meta.json")


def start(session, kind, p):
    try:
        return {"job": jobs.launch(session, kind, p)}
    except jobs.Busy as e:
        raise HTTPException(409, str(e))


@app.post("/api/sessions", status_code=202)
def upload(video: UploadFile = File(...)):
    if not (video.filename or "").lower().endswith(".mp4"):
        raise HTTPException(415, "Choisir une vidéo MP4.")
    session = jobs.fresh()
    try:
        copied = 0
        with (session / "original.mp4").open("wb") as f:
            while block := video.file.read(1024 * 1024):
                copied += len(block)
                if copied > CFG["max_upload_mib"] * 2**20:
                    raise HTTPException(413, "Vidéo trop volumineuse.")
                f.write(block)
        r = start(session, "import", {})
    except BaseException:
        shutil.rmtree(session, ignore_errors=True)
        raise
    finally:
        video.file.close()
    return {"id": session.name, **r}


@app.get("/api/sessions/{sid}")
def status(sid: str):
    session = resolve(sid)
    with jobs.lock:
        s = state_of(session)
        s["source_available"] = (session / "original.mp4").is_file()
        revision = s["media"] or s["busy"]
        s["poster_available"] = bool(revision and pic(session / revision / "work", 0, "jpg").is_file())
        if s["media"]:
            _, m = media_for(session, s)
            s["meta"] = {k: v for k, v in m.items() if k not in ("pts", "durations")}
        if s["busy"]:
            try:
                s["progress"] = read(session / s["busy"] / "progress.json")
            except PermissionError:
                # The next status poll will read the counter again.
                s["progress"] = {
                    "done": 0,
                    "total": 0,
                    "label": "Tâche en cours · compteur momentanément indisponible",
                }
        return s


@app.post("/api/sessions/{sid}/prepare", status_code=202)
def retry_import(sid: str):
    session = resolve(sid)
    with jobs.lock:
        s = state_of(session, idle=True)
        require(not s["media"], "Vidéo déjà prête.")
        require((session / "original.mp4").is_file(), "Vidéo originale absente.")
        return start(session, "import", {})


@app.get("/api/sessions/{sid}/poster")
def poster(sid: str):
    session = resolve(sid)
    with jobs.lock:
        s = state_of(session)
        revision = s["media"] or s["busy"]
        if revision:
            first = pic(session / revision / "work", 0, "jpg")
            if first.is_file():
                return Response(first.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    raise HTTPException(404, "Première image en préparation.")


@app.post("/api/sessions/{sid}/segment", status_code=202)
def segment(sid: str, edit: Edit):
    session = resolve(sid)
    with jobs.lock:
        s = state_of(session, True)
        _, m = media_for(session, s)
        if edit.frame >= m["count"] or any(
            not (0 <= q[0] < m["work_width"] and 0 <= q[1] < m["work_height"])
            for q in edit.points + edit.brush
        ):
            raise HTTPException(422, "Coordonnées hors image.")
        if any(not 1 <= q[3] <= 64 for q in edit.brush):
            raise HTTPException(422, "Rayon hors limites.")
        require(
            edit.points or edit.brush or edit.absent,
            "Ajouter un clic ou une correction.",
        )
        if edit.points and not any(q[2] for q in edit.points):
            raise HTTPException(
                422, "Un clic positif est nécessaire pour identifier l’objet."
            )
        committed = s.get("preprocessing", "none")
        config = edit.model_dump()
        config["preprocessing"] = edit.preprocessing or committed
        require(
            config["preprocessing"] == committed or any(q[2] for q in edit.points),
            "Pour changer le prétraitement, recalculer un masque avec un clic positif.",
        )
        return start(session, "segment", config)


@app.post("/api/sessions/{sid}/track", status_code=202)
def track(sid: str):
    session = resolve(sid)
    with jobs.lock:
        s = state_of(session, True)
        require(s["anchors"], "Sélectionner au moins une image clé.")
        return start(session, "track", {})


@app.post("/api/sessions/{sid}/accept")
def accept(sid: str):
    session = resolve(sid)
    with jobs.lock:
        s = state_of(session, True)
        require(s["track"], "Propager les masques avant validation.")
        s["accepted"] = True
        write(session / "state.json", s)
    return {"accepted": True}


@app.post("/api/sessions/{sid}/preview", status_code=202)
def mask_preview(sid: str, config: Render):
    session = resolve(sid)
    with jobs.lock:
        state = state_of(session, True)
        require(state["track"], "Propager le suivi avant de prévisualiser les masques.")
        return start(session, "preview", config.model_dump())


@app.post("/api/sessions/{sid}/render", status_code=202)
def render(sid: str, config: Render):
    session = resolve(sid)
    with jobs.lock:
        s = state_of(session, True)
        require(s["accepted"] and s["track"], "Vérifier puis valider le suivi.")
        if config.engine == "propainter_finetuned":
            require(PROPAINTER_DECODER.is_file(), "Terminer le fine-tuning ProPainter avant d'utiliser ce moteur.")
        if config.engine == "reference":
            _, meta = media_for(session, s)
            if config.reference_frame is None or config.reference_frame >= meta["count"]:
                raise HTTPException(422, f"Choisir une image de fond entre 1 et {meta['count']}.")
        return start(session, "render", config.model_dump())


@app.post("/api/sessions/{sid}/cancel")
def cancel(sid: str):
    return {"cancelled": jobs.cancel(resolve(sid))}


@app.get("/api/sessions/{sid}/frame/{i}")
def frame(sid: str, i: int, overlay: bool = True, final: bool = False,
          preprocessing: PreprocessingMethod = "none"):
    session = resolve(sid)
    with jobs.lock:
        s = state_of(session)
        media, m = media_for(session, s)
        if not 0 <= i < m["count"]:
            raise HTTPException(404, "Image absente.")
        path = pic(media / "work", i, "jpg")
        a = s["anchors"].get(str(i))
        mask = None
        if final and (s.get("preview") or s.get("render")):
            mask = pic(session / (s.get("preview") or s["render"]) / "masks", i)
        elif a:
            mask = pic(session / a["job"], i)
        elif s["track"]:
            mask = pic(session / s["track"], i)
        if preprocessing == "none" and (not overlay or mask is None):
            return FileResponse(path, headers={"Cache-Control": "no-store"})
        b = image(path)
        if preprocessing != "none":
            b = preprocess(b, preprocessing)
        if overlay and mask is not None:
            u = image(mask, True)
            selected = u > 0
            b[selected] = np.uint8(0.55 * b[selected] + 0.45 * np.array([155, 225, 45]))
            contours, _ = cv2.findContours(u, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(b, contours, -1, (184, 255, 111), 1)
        return Response(
            cv2.imencode(".jpg", b)[1].tobytes(),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )


@app.get("/api/sessions/{sid}/video/{kind}")
def video(sid: str, kind: Literal["preview", "original", "result", "download"]):
    session = resolve(sid)
    s = state_of(session)
    if kind == "original":
        original = session / "original.mp4"
        if not original.is_file():
            raise HTTPException(404, "Vidéo originale absente.")
        return FileResponse(original, media_type="video/mp4", headers={"Cache-Control": "no-store"})
    media, _ = media_for(session, s)
    if kind in ("result", "download"):
        require(s["render"], "Export vérifié indisponible.")
    path = (
        media / "preview.mp4"
        if kind == "preview"
        else session / s["render"] / "result.mp4"
    )
    return FileResponse(
        path,
        media_type="video/mp4",
        filename="VisionErase.mp4" if kind == "download" else None,
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/device")
def device():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            timeout=3,
            text=True,
        ).splitlines()[0]
        name, used, total = out.rsplit(",", 2)
        return dict(name=name, used_mib=int(used), total_mib=int(total))
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return dict(name="Télémétrie GPU indisponible", used_mib=None, total_mib=None)


app.mount("/", StaticFiles(directory=ROOT / "app", html=True), name="studio")

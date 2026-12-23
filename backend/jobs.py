"""Single local compute slot. Previous revisions survive failed or cancelled work."""

import logging
import shutil
import subprocess
import sys
import threading
import time
import uuid
import psutil
from backend.common import ROOT, STORE, read, write

log = logging.getLogger("visionerase")
lock = threading.RLock()
active = None


class Busy(Exception):
    pass


def kill_tree(p):
    try:
        children = psutil.Process(p.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        children = []
    for child in reversed(children):
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    if p.poll() is None:
        p.kill()
    p.wait(timeout=15)
    psutil.wait_procs(children, timeout=3)


def recover():
    STORE.mkdir(parents=True, exist_ok=True)
    # Recover only unpublished staging directories. A cancelled partial can never become a download.
    for file in STORE.glob("*/state.json"):
        state = read(file)
        if state.get("busy"):
            job = file.parent / state["busy"]
            state.update(busy=None, last_error="La tâche précédente a été interrompue.")
            write(file, state)
            shutil.rmtree(job, ignore_errors=True)


def fresh():
    s = STORE / uuid.uuid4().hex
    s.mkdir(parents=True)
    write(
        s / "state.json",
        dict(
            media=None,
            preprocessing="none",
            anchors={},
            track=None,
            flags=[],
            accepted=False,
            render=None,
            busy=None,
            metrics={},
            last_error=None,
        ),
    )
    return s


def launch(session, kind, params):
    global active
    with lock:
        if active is not None:
            raise Busy("Une tâche utilise déjà le moteur local.")
        state = read(session / "state.json")
        job = session / uuid.uuid4().hex
        job.mkdir()
        write(job / "request.json", dict(kind=kind, params=params, state=state))
        write(job / "progress.json", dict(done=0, total=0, label="Initialisation"))
        with (job / "worker.log").open("wb") as out:
            p = subprocess.Popen(
                [sys.executable, "-m", "backend.worker", str(job)],
                cwd=ROOT,
                stdout=out,
                stderr=out,
            )
        active = dict(job=job, process=p, cancel=False)
        state.update(busy=job.name, last_error=None)
        write(session / "state.json", state)
        threading.Thread(
            target=watch, args=(session, job, p, kind), daemon=True
        ).start()
        return job.name


def revisions(state):
    return {
        v
        for v in [
            state.get("media"),
            state.get("track"),
            state.get("render"),
            state.get("preview"),
            *(a["job"] for a in state["anchors"].values()),
        ]
        if v
    }


def watch(session, job, p, kind):
    global active
    peak = 0
    start = time.perf_counter()
    try:
        proc = psutil.Process(p.pid)
    except psutil.Error:
        proc = None
    while p.poll() is None:
        try:
            if proc is None:
                p.wait()
                break
            rss = proc.memory_info().rss
            for c in proc.children(recursive=True):
                try:
                    rss += c.memory_info().rss
                except psutil.Error:
                    pass
            peak = max(peak, rss)
        except psutil.Error:
            pass
        time.sleep(0.12)
    with lock:
        state = read(session / "state.json")
        before = revisions(state)
        success = (
            p.returncode == 0
            and (job / "commit.json").exists()
            and not active["cancel"]
        )
        if success:
            record = read(job / "commit.json")
            r = record["result"]
            elapsed = time.perf_counter() - start
            stats = dict(
                **record["timings"],
                **record["gpu"],
                peak_ram_mib=round(peak / 2**20, 1),
                elapsed_s=round(elapsed, 3),
            )
            if kind == "segment":
                state["anchors"][str(r["frame"])] = r["anchor"]
                state["preprocessing"] = r.get("preprocessing", "none")
                state.update(
                    track=None, flags=[], accepted=False, render=None, preview=None
                )
                for k in ("track", "preview", "render"):
                    state["metrics"].pop(k, None)
            else:
                state.update(r)
                if kind == "track":
                    state.update(accepted=False, render=None, preview=None)
                    state["metrics"].pop("render", None)
            if kind == "render":
                stats["fps_processing"] = r["verified"]["frames"] / max(
                    stats["reconstruction_s"], 1e-6
                )
            state["metrics"][kind] = stats
        else:
            fail = read(job / "failure.json") if (job / "failure.json").exists() else {}
            state["last_error"] = (
                "Tâche annulée."
                if active["cancel"]
                else fail.get("message")
                or f"Échec du worker ({p.returncode}). Consulter last_worker.log."
            )
            shutil.copyfile(job / "worker.log", session / "last_worker.log")
        state["busy"] = None
        write(session / "state.json", state)
        for stale in before - revisions(state):
            shutil.rmtree(session / stale, ignore_errors=True)
        if not success:
            shutil.rmtree(job, ignore_errors=True)
        active = None


def cancel(session=None):
    with lock:
        if active and (session is None or active["job"].parent == session):
            active["cancel"] = True
            kill_tree(active["process"])
            return True
        return False

"""Optional Chromium acceptance test. Requires Playwright and a Chromium executable."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

from backend.common import ROOT
from playwright.sync_api import sync_playwright, expect


def run(executable, out, port):
    errors = []
    with tempfile.TemporaryDirectory() as td:
        env = os.environ.copy()
        env["VISIONERASE_OUTPUTS"] = td
        with (Path(td) / "server.log").open("wb") as log:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "backend.api:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                ],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=log,
            )
            url = f"http://127.0.0.1:{port}"
            try:
                for _ in range(100):
                    if proc.poll() is not None:
                        raise RuntimeError("Le serveur de test n’a pas démarré.")
                    try:
                        with urlopen(url, timeout=1):
                            break
                    except OSError:
                        time.sleep(0.1)
                with sync_playwright() as pw:
                    options = {"executable_path": str(executable)} if executable else {}
                    browser = pw.chromium.launch(headless=True, **options)
                    page = browser.new_page(viewport={"width": 1440, "height": 1000})
                    page.on("pageerror", lambda e: errors.append(str(e)))
                    page.goto(url)
                    page.locator("#file").set_input_files(
                        str(ROOT / "examples/pipeline/original.mp4")
                    )
                    expect(page.locator("#canvas")).to_be_visible(timeout=60000)
                    b = page.locator("#canvas").bounding_box()
                    page.mouse.click(
                        b["x"] + 0.22 * b["width"], b["y"] + 0.55 * b["height"]
                    )
                    page.select_option("#contour", "large")
                    page.locator("#seg").click()
                    expect(page.locator("#track")).to_be_enabled(timeout=120000)
                    page.locator("#track").click()
                    expect(page.locator("#accept")).to_be_enabled(timeout=240000)
                    page.select_option("#method", "adaptive")
                    page.locator("#preview").click()
                    expect(page.locator("#finalMask")).to_be_enabled(timeout=90000)
                    page.locator("#accept").click()
                    expect(page.locator("#render")).to_be_enabled(timeout=20000)
                    page.select_option("#mode", "quality")
                    page.locator("#render").click()
                    expect(page.locator("#download")).to_be_visible(timeout=300000)
                    page.locator("#next").click()
                    page.locator("#sync").click()
                    page.wait_for_function(
                        "document.getElementById('output').readyState >= 2"
                    )
                    media = page.evaluate(
                        """() => ["original","output"].map(id=>{const v=document.getElementById(id);return {id,width:v.videoWidth,duration:v.duration,ready:v.readyState,error:v.error?.message||null}})"""
                    )
                    assert (
                        all(m["width"] == 192 and not m["error"] for m in media)
                        and not errors
                    )
                    sid = page.evaluate("new URL(location.href).searchParams.get('session')")
                    response = page.request.get(f"{url}/api/sessions/{sid}")
                    assert response.ok
                    state = response.json()
                    verified = state["verified"]
                    assert state.get("preprocessing", "none") == "none"
                    assert verified["frames"] == 6 and verified["audio_tracks"] == 1
                    assert verified["pts_verified"] and verified["audio_payload_verified"]
                    record = {
                        "browser": browser.version,
                        "mode": "quality",
                        "engine": "propainter",
                        "media": media,
                        "js_errors": errors,
                        "preview_before_render": True,
                        "preprocessing": state.get("preprocessing", "none"),
                        "verified": verified,
                    }
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_text(json.dumps(record, indent=2))
                    browser.close()
            finally:
                proc.terminate()
                proc.wait(timeout=20)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--chromium", type=Path)
    p.add_argument("--port", type=int, default=8756)
    p.add_argument("--out", type=Path, default=Path("outputs/browser.json"))
    a = p.parse_args()
    run(a.chromium, a.out, a.port)

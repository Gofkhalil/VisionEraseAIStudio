"""Recette Chromium d'un studio déjà démarré sur un dossier de sessions de test."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from processing.preprocessing import FILTERS


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    errors = []
    observed = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=str(args.chromium) if args.chromium else None,
            headless=True,
        )
        page = browser.new_page(viewport={"width": 1600, "height": 1080})
        page.set_default_timeout(15000)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(args.url)
        page.locator("#file").set_input_files(str(args.video.resolve()))
        expect(page.locator("#canvas")).to_be_visible(timeout=90000)
        sid = page.evaluate("new URL(location.href).searchParams.get('session')")
        base = f"{args.url}/api/sessions/{sid}"

        def state():
            response = page.request.get(base)
            assert response.ok, response.text()
            return response.json()

        def wait_revision(key, old, timeout=240):
            until = time.monotonic() + timeout
            while time.monotonic() < until:
                status = state()
                if not status["busy"]:
                    if status["last_error"]:
                        raise RuntimeError(status["last_error"])
                    if status.get(key) != old and status.get(key):
                        return status
                page.wait_for_timeout(400)
            raise TimeoutError(f"Révision {key} non publiée.")

        def capture(name, locator="#editor"):
            page.wait_for_timeout(350)
            page.locator(locator).screenshot(path=str(args.out / name))

        meta = state()["meta"]
        expected_width, expected_height = meta["work_width"], meta["work_height"]
        assert 0 <= args.x < expected_width and 0 <= args.y < expected_height
        capture("01_import.png")
        box = page.locator("#canvas").bounding_box()
        page.mouse.click(
            box["x"] + (args.x + 0.5) / expected_width * box["width"],
            box["y"] + (args.y + 0.5) / expected_height * box["height"],
        )
        # Vérifier chaque option, puis terminer sur le filtre retenu pour la démonstration.
        order = [name for name in FILTERS if name != args.method] + [args.method]
        for method in order:
            old = state()
            page.select_option("#preprocessing", method)
            if method != old.get("preprocessing", "none"):
                expect(page.locator("#track")).to_be_disabled()
                capture(f"02_apercu_{method}.png")
                if method == args.method:
                    capture("02_reglage.png", ".preprocessing")
            page.select_option("#contour", args.contour)
            page.locator("#seg").click()
            segmented = wait_revision("anchors", old["anchors"])
            expect(page.locator("#track")).to_be_enabled(timeout=30000)
            assert segmented["preprocessing"] == method
            assert segmented["anchors"]["0"]["preprocessing"] == method
            capture(f"03_masque_{method}.png")
            page.locator("#track").click()
            tracked = wait_revision("track", None, timeout=360)
            expect(page.locator("#accept")).to_be_enabled(timeout=30000)
            track_request = args.store / sid / tracked["track"] / "request.json"
            assert json.loads(track_request.read_text(encoding="utf-8"))["state"]["preprocessing"] == method
            observed.append({
                "method": method, "preprocessing": tracked["preprocessing"],
                "anchor_fraction": segmented["anchors"]["0"]["fraction"],
                "click": segmented["anchors"]["0"]["points"],
                "tracking_frames": len(list((args.store / sid / tracked["track"]).glob("*.png"))),
                "segmentation_s": tracked["metrics"]["segment"]["segmentation_s"],
                "tracking_s": tracked["metrics"]["track"]["tracking_s"],
            })
            assert observed[-1]["tracking_frames"] == meta["count"]
            # Un nouvel appel segment doit conserver le clic de l'image clé.
            print(f"{method}: segmentation et suivi vérifiés", flush=True)

        # Persistance après rechargement de la session et bascule d'aperçu.
        page.reload()
        expect(page.locator("#canvas")).to_be_visible(timeout=60000)
        expect(page.locator("#preprocessing")).to_have_value(args.method)
        expect(page.locator("#accept")).to_be_enabled()
        page.uncheck("#showFiltered")
        capture("04_image_source.png")
        page.check("#showFiltered")
        capture("05_image_filtree.png")
        page.locator("#frame").fill(str(meta["count"] // 2))
        page.locator("#position").wait_for()
        capture("06_suivi.png")
        page.select_option("#method", "fixed")
        page.locator("#fixed").fill(str(args.margin))
        page.locator("#preview").click()
        wait_revision("preview", None, timeout=180)
        expect(page.locator("#finalMask")).to_be_enabled(timeout=30000)
        capture("07_masque_prepare.png")
        page.locator("#accept").click()
        expect(page.locator("#render")).to_be_enabled(timeout=30000)
        page.select_option("#engine", "propainter")
        page.select_option("#mode", args.mode)
        page.locator("#render").click()
        rendered = wait_revision("render", None, timeout=900)
        expect(page.locator("#download")).to_be_visible(timeout=40000)
        assert rendered["verified"]["frames"] == meta["count"]
        assert rendered["verified"]["pts_verified"]
        assert rendered["verified"]["audio_payload_verified"]
        page.wait_for_function("document.getElementById('output').readyState >= 2")
        page.evaluate("""async () => {
            for (const id of ['original', 'output']) {
                const v = document.getElementById(id);
                v.pause();
                v.currentTime = Math.min(0.5, v.duration / 2);
            }
        }""")
        page.wait_for_timeout(550)
        capture("08_export.png", "#results")
        page.screenshot(path=str(args.out / "09_studio_complet.png"), full_page=True)
        with page.expect_download() as downloaded:
            page.locator("#download").click()
        downloaded.value.save_as(str(args.out / "resultat.mp4"))
        shutil.copyfile(args.video, args.out / "source.mp4")
        assert hashlib.sha256(args.video.read_bytes()).digest() == hashlib.sha256(
            (args.store / sid / "original.mp4").read_bytes()
        ).digest()
        assert not errors, errors
        report = {
            "session": sid, "url": page.url, "browser": browser.version,
            "source": args.video.name, "source_intacte": True, "mode": args.mode,
            "preprocessing": args.method, "filter_checks": observed,
            "reload_preserved_filter": True, "verified": rendered["verified"],
            "metrics": rendered["metrics"], "js_errors": errors,
        }
        (args.out / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report["verified"], ensure_ascii=False), flush=True)
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:7861")
    parser.add_argument("--chromium", type=Path)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--x", type=int, required=True)
    parser.add_argument("--y", type=int, required=True)
    parser.add_argument("--method", choices=FILTERS, default="median")
    parser.add_argument("--contour", choices=["auto", "large", "small"], default="auto")
    parser.add_argument("--mode", choices=["fast", "quality", "quality_extended"], default="fast")
    parser.add_argument("--margin", type=int, default=3)
    run(parser.parse_args())

"""Regression checks for preparing a saved original and streaming its native frames."""
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from backend import api, jobs
from backend.common import ROOT, pic, read, write
from processing.media import acquire, dump_image, image
from processing.restore import restore
from evaluation.scenes import make_video


class ImportTests(unittest.TestCase):
    def test_saved_original_before_editing_and_retry(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(api, "STORE", Path(tmp)), patch.object(jobs, "STORE", Path(tmp)), TestClient(api.app) as client:
            session = jobs.fresh()
            shutil.copy(ROOT / "app/demo.mp4", session / "original.mp4")
            base = "/api/sessions/" + session.name
            self.assertTrue(client.get(base).json()["source_available"])
            response = client.get(base + "/video/original", headers={"Range": "bytes=0-15"})
            self.assertEqual(response.status_code, 206)
            self.assertEqual(len(response.content), 16)
            self.assertEqual(client.get(base + "/frame/0").status_code, 409)
            with patch.object(jobs, "launch", return_value="j") as launch:
                self.assertEqual(client.post(base + "/prepare").status_code, 202)
                launch.assert_called_once_with(session, "import", {})
            state = read(session / "state.json")
            job = uuid.uuid4().hex
            state["busy"] = job
            write(session / "state.json", state)
            self.assertEqual(client.post(base + "/prepare").status_code, 409)
            work = session / job / "work"
            work.mkdir(parents=True)
            write(work.parent / "progress.json", dict(label="Décodage", done=1, total=2))
            dump_image(pic(work, 0, "jpg"), np.zeros((4, 6, 3), np.uint8))
            self.assertTrue(client.get(base).json()["poster_available"])
            self.assertEqual(client.get(base + "/poster").content, pic(work, 0, "jpg").read_bytes())

    def test_streamed_and_cached_reconstruction_identical_across_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "original.mp4"
            make_video(source, n=11, w=192, h=128)
            old, new, masks = (root / d for d in ("old", "new", "masks"))
            for folder in (old, new, masks):
                folder.mkdir()
            silent = lambda *_: None
            meta = acquire(source, old, silent)
            modern = acquire(source, new, silent, keep_full=False)
            self.assertFalse((new / "full").exists())
            self.assertEqual(meta["pts"], modern["pts"])
            mask = np.zeros((128, 192), np.uint8)
            mask[22:42, 65:85] = 255
            for i in range(meta["count"]):
                dump_image(pic(masks,i), mask)
            for native in (False, True):
                outs = []
                for folder in (old, new):
                    dest = root / f"{folder.name}-{native}"
                    dest.mkdir()
                    restore(folder, masks, dest, modern, "fast", "neighbors", native, silent)
                    outs.append(dest)
                for i in range(meta["count"]):
                    np.testing.assert_array_equal(image(pic(outs[0],i)), image(pic(outs[1],i)))

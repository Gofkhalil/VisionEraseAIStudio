import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend import api, jobs
from backend.common import pic, read, write
from processing.media import dump_image
from processing.preprocessing import FILTERS, preprocess


class PreprocessingTests(unittest.TestCase):
    def test_filters_preserve_shape_and_source(self):
        frame = np.random.default_rng(68).integers(0, 256, (48, 80, 3), dtype=np.uint8)
        source = frame.copy()
        for method in FILTERS:
            with self.subTest(method=method):
                output = preprocess(frame, method)
                self.assertEqual(output.shape, frame.shape)
                self.assertEqual(output.dtype, np.uint8)
                np.testing.assert_array_equal(frame, source)
        self.assertFalse(np.array_equal(preprocess(frame, "median"), source))
        np.testing.assert_array_equal(preprocess(frame), source)
        with self.assertRaises(ValueError):
            preprocess(frame, "unknown")

    def test_preview_and_segment_filter_contract(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(api, "STORE", Path(temp)), patch.object(jobs, "STORE", Path(temp)), TestClient(api.app) as client:
            session = jobs.fresh()
            media = session / "media"
            work = media / "work"
            work.mkdir(parents=True)
            frame = np.random.default_rng(68).integers(0, 256, (48, 80, 3), dtype=np.uint8)
            original = pic(work, 0, "jpg")
            dump_image(original, frame)
            source_bytes = original.read_bytes()
            write(media / "meta.json", dict(count=1, work_width=80, work_height=48))
            state = read(session / "state.json")
            # Ancienne session sans le nouveau champ.
            state.pop("preprocessing")
            state["media"] = media.name
            write(session / "state.json", state)
            base = f"/api/sessions/{session.name}"
            raw = client.get(base + "/frame/0?overlay=false")
            self.assertEqual(raw.content, source_bytes)
            filtered = client.get(base + "/frame/0?overlay=false&preprocessing=median")
            self.assertEqual(filtered.status_code, 200)
            self.assertNotEqual(filtered.content, source_bytes)
            self.assertEqual(cv2.imdecode(np.frombuffer(filtered.content, np.uint8), 1).shape, frame.shape)
            self.assertEqual(original.read_bytes(), source_bytes)
            self.assertEqual(client.get(base + "/frame/0?preprocessing=invalid").status_code, 422)
            with patch.object(jobs, "launch", return_value="job") as launch:
                response = client.post(base + "/segment", json={
                    "frame": 0, "points": [[20, 20, 1]], "preprocessing": "bilateral"
                })
                self.assertEqual(response.status_code, 202)
                self.assertEqual(launch.call_args.args[2]["preprocessing"], "bilateral")
                response = client.post(base + "/segment", json={
                    "frame": 0, "brush": [[20, 20, 1, 3]], "preprocessing": "clahe"
                })
                self.assertEqual(response.status_code, 409)


if __name__ == "__main__":
    unittest.main()

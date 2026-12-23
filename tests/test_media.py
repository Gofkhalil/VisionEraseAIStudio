import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path
import av
from evaluation.scenes import make_video
from processing.media import acquire, export, probe


def payloads(path):
    digests = {}
    with av.open(str(path)) as c:
        if not c.streams.audio:
            return []
        for pkt in c.demux(c.streams.audio):
            if pkt.size:
                digests.setdefault(pkt.stream.index, hashlib.sha256()).update(
                    bytes(pkt)
                )
    return [v.hexdigest() for v in digests.values()]


class MediaTests(unittest.TestCase):
    def roundtrip(self, mode):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "entrée.mp4"
            generated = root / "demo.mp4"
            make_video(generated, n=8, w=192, h=128)
            cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(generated)]
            if mode == "vfr":
                cmd += [
                    "-vf",
                    "setpts='if(lt(N,4),N,2*N-4)/(8*TB)'",
                    "-fps_mode",
                    "vfr",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-bf",
                    "0",
                ]
            if mode == "audio":
                cmd[5:5] = ["-display_rotation:v:0", "90"]
                cmd += ["-map", "0:v", "-map", "0:a", "-map", "0:a", "-c", "copy"]
            if mode == "offset":
                cmd += ["-map", "0", "-c", "copy", "-output_ts_offset", "0.5"]
            subprocess.run(cmd + [str(src)], check=True)
            m = root / "import"
            m.mkdir()
            o = root / "export"
            o.mkdir()
            meta = acquire(src, m, lambda *_: None)
            if mode == "vfr":
                self.assertTrue(meta["vfr"])
                self.assertAlmostEqual(
                    meta["seconds"],
                    float(probe(src)["streams"][0]["duration"]),
                    places=4,
                )
            if mode == "audio":
                self.assertEqual(
                    (meta["width"], meta["height"], meta["audio"]), (128, 192, 2)
                )
            info = export(src, m / "full", meta, o, lambda *_: None)
            self.assertEqual(info["frames"], meta["count"])
            self.assertGreater(meta["count"], 4)
            self.assertEqual(payloads(src), payloads(o / "result.mp4"))

    def test_vfr_silent(self):
        self.roundtrip("vfr")

    def test_rotation_two_audio_streams(self):
        self.roundtrip("audio")

    def test_nonzero_start(self):
        self.roundtrip("offset")

"""Regression tests for interrupted Windows model installations (offline)."""
import hashlib
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from scripts import install_models as installer


class ModelInstallTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        self.assets = root / "assets"
        self.urls = []
        self.item = {"repo": "owner/ProPainter", "commit": "abc123", "roots": ["model", "RAFT"]}
        self.code = {"model/net.py": b"x = 1\n", "RAFT/raft.py": b"y = 2\n"}
        self.item["source_sha256"] = installer.signature({
            name: hashlib.sha256(data).hexdigest() for name, data in self.code.items()
        })
        self.archive = root / "repo.zip"
        with zipfile.ZipFile(self.archive, "w") as archive:
            for name, data in {**self.code, "LICENSE": b"licence", "web-demos/hugging_face/ui.py": b"unused"}.items():
                archive.writestr("ProPainter-abc123/" + name, data)
        self.weight = b"official fixture"
        manifest = {"sam": self.item, "pro": self.item, "checkpoints": {
            "model.pth": ["local://weight", hashlib.sha256(self.weight).hexdigest()]
        }}
        self.enterContext(patch.object(installer, "ASSETS", self.assets))
        self.enterContext(patch.object(installer, "MANIFEST", manifest))
        self.enterContext(patch.object(installer, "fetch", side_effect=self.fetch))

    def fetch(self, url, target):
        self.urls.append(url)
        target.write_bytes(self.weight if url == "local://weight" else self.archive.read_bytes())

    def test_locked_windows_file_retried_no_directory_rename(self):
        real_replace = os.replace
        errors = [5, 32]
        def intermittent_lock(src, dst):
            self.assertTrue(Path(src).is_file())
            if errors:
                exc = PermissionError("fichier occupé")
                exc.winerror = errors.pop(0)
                raise exc
            return real_replace(src, dst)
        with patch.object(installer.os, "replace", side_effect=intermittent_lock), patch.object(installer.time, "sleep"):
            installer.install()
        self.assertEqual(errors, [])
        self.assertFalse((self.assets / "pro/web-demos").exists())
        self.assertTrue((self.assets / "pro/LICENSE").is_file())
        self.urls.clear()
        installer.install()
        installer.install(check=True)
        self.assertEqual(self.urls, [])

    def test_interruption_then_resume(self):
        real_publish = installer.publish
        def interrupt(source, destination):
            if destination == self.assets / "pro/model/net.py":
                raise RuntimeError("interruption")
            real_publish(source, destination)
        with patch.object(installer, "publish", side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                installer.install()
        self.assertFalse((self.assets / "pro/REVISION").exists())
        self.assertTrue((self.assets / "pro/RAFT/raft.py").is_file())
        with self.assertRaisesRegex(RuntimeError, "incomplètes"):
            installer.install(check=True)
        self.urls.clear()
        installer.install()
        self.assertEqual(len(self.urls), 2)  # Only missing pro sources and one weight.
        installer.install(check=True)

    def test_bad_archive_never_publishes(self):
        self.item["source_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Empreinte"):
            installer.install()
        self.assertFalse((self.assets / "sam").exists())

    def test_foreign_source_preserved(self):
        custom = self.assets / "pro/model/net.py"
        custom.parent.mkdir(parents=True)
        custom.write_bytes(b"local edits")
        with self.assertRaisesRegex(RuntimeError, "Source locale différente"):
            installer.install()
        self.assertEqual(custom.read_bytes(), b"local edits")
        self.assertFalse((self.assets / "pro/REVISION").exists())

    def test_missing_assets_check_is_read_only(self):
        with self.assertRaisesRegex(RuntimeError, "incomplètes"):
            installer.install(check=True)
        self.assertFalse(self.assets.exists())
        self.assertEqual(self.urls, [])

    def test_persistent_lock_identifies_filename_and_leaves_no_revision(self):
        with patch.object(installer.os, "replace", side_effect=PermissionError("occupé")), patch.object(installer.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "Écriture toujours bloquée"):
                installer.install()
        self.assertFalse((self.assets / "sam/REVISION").exists())

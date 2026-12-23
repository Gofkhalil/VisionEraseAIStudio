"""Fetch exact upstream source archives and verify every checkpoint before publication."""

import argparse
import hashlib
import os
import shutil
import sys
import time
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from backend.common import ASSETS, MANIFEST


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signature(entries):
    checksum = hashlib.sha256()
    for name in sorted(entries):
        checksum.update(name.encode() + b"\0" + bytes.fromhex(entries[name]))
    return checksum.hexdigest()


def source_files(folder, roots):
    return {
        p.relative_to(folder).as_posix(): digest(p)
        for root in roots for p in (folder / root).rglob("*")
        if p.suffix in (".py", ".yaml") and p.is_file()
    }


def fetch(url, target):
    with urllib.request.urlopen(url, timeout=120) as stream, target.open("wb") as out:
        shutil.copyfileobj(stream, out)


def publish(staged, destination):
    """Replace one closed file on the same volume, allowing transient Windows locks."""
    for attempt in range(9):
        try:
            os.replace(staged, destination)
            return
        except OSError as exc:
            if not isinstance(exc, PermissionError) and getattr(exc, "winerror", 0) not in (5, 32, 33):
                raise
            if attempt == 8:
                raise RuntimeError(
                    f"Écriture toujours bloquée : {destination}. Fermer le processus qui "
                    "utilise ce fichier, vérifier le droit d'écriture puis relancer Reparer.ps1."
                ) from exc
            time.sleep(min(0.1 * 2**attempt, 1.5))


def source_payload(archive, item):
    """Read just the signed Python/YAML trees and the upstream licence notices."""
    prefix = f"{item['repo'].split('/')[-1]}-{item['commit']}/"
    payload = {}
    signed = {}
    with zipfile.ZipFile(archive) as zipped:
        for entry in zipped.infolist():
            name = entry.filename
            if not name.startswith(prefix):
                raise ValueError("Préfixe de l'archive amont inattendu.")
            rel = name[len(prefix):]
            if not rel or entry.is_dir():
                continue
            path = PurePosixPath(rel)
            if path.is_absolute() or ".." in path.parts or "\\" in rel or ":" in rel:
                raise ValueError("Chemin inattendu dans l'archive amont.")
            code = path.parts[0] in item["roots"] and path.suffix in (".py", ".yaml")
            notice = len(path.parts) == 1 and path.name.startswith(("LICENSE", "NOTICE"))
            if not (code or notice):
                continue
            if rel != path.as_posix() or rel in payload:
                raise ValueError("Nom de fichier ambigu dans l'archive.")
            data = zipped.read(entry)
            payload[rel] = data
            if code:
                signed[rel] = hashlib.sha256(data).hexdigest()
    if signature(signed) != item["source_sha256"]:
        raise ValueError(f"Empreinte des sources incorrecte : {item['repo']}")
    return payload, signed


def ensure_source(key, check, temp):
    item = MANIFEST[key]
    target = ASSETS / key
    stamp = target / "REVISION"
    existing = source_files(target, item["roots"])
    correct_stamp = stamp.is_file() and stamp.read_text(encoding="utf-8").strip() == item["commit"]
    if correct_stamp and signature(existing) == item["source_sha256"]:
        return
    if check:
        raise RuntimeError(f"Sources incomplètes ou différentes : {target}. Exécuter scripts/Reparer.ps1.")
    if stamp.exists() and not correct_stamp:
        raise RuntimeError(f"Autre révision dans {target}. La déplacer avant de relancer la réparation.")
    print(f"Installation des sources {item['repo']}...", flush=True)
    archive = temp / "source.zip"
    fetch(f"https://codeload.github.com/{item['repo']}/zip/{item['commit']}", archive)
    payload, expected = source_payload(archive, item)
    for rel, actual in existing.items():
        if expected.get(rel) != actual:
            raise RuntimeError(f"Source locale différente : {target / rel}. La déplacer avant réparation.")
    target.mkdir(parents=True, exist_ok=True)
    staged = temp / "file.part"
    for rel, data in sorted(payload.items()):
        if rel in existing:
            continue
        dest = target / rel
        if dest.is_file() and dest.read_bytes() == data:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        staged.write_bytes(data)
        publish(staged, dest)
    if signature(source_files(target, item["roots"])) != item["source_sha256"]:
        raise ValueError(f"Vérification des sources installées impossible : {target}")
    staged.write_text(item["commit"], encoding="ascii")
    publish(staged, stamp)


def ensure_checkpoints(check, temp):
    for name, (url, sha) in MANIFEST["checkpoints"].items():
        target = ASSETS / name
        if target.is_file() and digest(target) == sha:
            continue
        if check:
            raise RuntimeError(f"Checkpoint absent ou incorrect : {name}. Exécuter scripts/Reparer.ps1.")
        print(f"Téléchargement de {name}...", flush=True)
        staged = temp / "checkpoint.part"
        fetch(url, staged)
        if digest(staged) != sha:
            raise ValueError(f"SHA-256 incorrect : {name}")
        publish(staged, target)


def install(check=False):
    def run(temp):
        for key in ("sam", "pro"):
            ensure_source(key, check, temp)
        ensure_checkpoints(check, temp)
    if check:
        run(None)
    else:
        ASSETS.mkdir(parents=True, exist_ok=True)
        # Only closed, individual scratch files go here. Never move or clean an upstream tree.
        with tempfile.TemporaryDirectory(dir=ASSETS, prefix=".ve-install-", ignore_cleanup_errors=True) as td:
            run(Path(td))
    print("Révisions et quatre checkpoints vérifiés.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument(
        "--lpips",
        action="store_true",
        help="Préparer aussi AlexNet pour les mesures hors ligne.",
    )
    args = ap.parse_args()
    try:
        install(args.check)
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
        print(f"Installation des modèles : {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    if args.lpips:
        import torch

        url, sha = MANIFEST["lpips_alexnet"]
        folder = Path(torch.hub.get_dir()) / "checkpoints"
        folder.mkdir(exist_ok=True, parents=True)
        target = folder / url.rsplit("/", 1)[1]
        if not target.exists() or digest(target) != sha:
            if args.check:
                raise RuntimeError("Poids AlexNet absents ou différents.")
            with tempfile.TemporaryDirectory(dir=folder) as td:
                tmp = Path(td) / target.name
                fetch(url, tmp)
                if digest(tmp) != sha:
                    raise ValueError("SHA-256 AlexNet incorrect")
                tmp.replace(target)
        print("Poids LPIPS / AlexNet vérifiés.")

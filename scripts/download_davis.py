"""Download the official DAVIS 2017 TrainVal 480p archive into data/DAVIS."""

import shutil, tempfile, urllib.request, zipfile
from pathlib import Path
from backend.common import ROOT


def main():
    dest = ROOT / "data"
    target = dest / "DAVIS"
    dest.mkdir(exist_ok=True)
    if (target / "ImageSets/2017/train.txt").is_file():
        print(f"Dataset présent : {target}")
        return
    if target.exists():
        raise FileExistsError(f"Répertoire incomplet déjà présent : {target}")
    with tempfile.TemporaryDirectory(dir=dest) as td:
        tmp = Path(td)
        archive = tmp / "trainval.zip"
        url = "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"
        with urllib.request.urlopen(url, timeout=120) as r, archive.open("wb") as o:
            shutil.copyfileobj(r, o)
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if name.startswith("DAVIS/") and not (".." in Path(name).parts):
                    z.extract(name, tmp)
        if not (tmp / "DAVIS/ImageSets/2017/val.txt").is_file():
            raise ValueError("Archive DAVIS incomplète")
        (tmp / "DAVIS").rename(target)
    print(target)


if __name__ == "__main__":
    main()

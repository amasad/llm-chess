"""Store the immutable traces separately from the checkout and deployment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json

from . import object_store
from .qwen_edit_readout import data, digest, seal, screen

FILES = ("pairs.json", "offers.json", "ends.json", "parity.npz", "live.npz", "fit.npz", "ends.npz", "projected.npz")
MANIFEST = screen.ROOT / "qwen_edit_archive.json"


def transfer(mode, name, manifest):
    path = data.WORK / name
    if mode == "save":
        value = digest(path)
        key = f"chess-trainer/qwen-edit/{value}/{name}"
        if not object_store.exists(key) and not object_store.upload_file(str(path), key):
            raise RuntimeError("archive failed: "+name)
    else:
        value = manifest[name]["sha"]
        key = f"chess-trainer/qwen-edit/{value}/{name}"
        if key != manifest[name]["key"]:
            raise ValueError("wrong archive key")
        if path.exists():
            if digest(path) != value:
                raise ValueError("a different local copy exists")
            return manifest[name]
    tmp = path.with_suffix(".check"+path.suffix)
    if not object_store.download_file(key, str(tmp)) or digest(tmp) != value:
        raise RuntimeError("readback failed: "+name)
    if mode == "save":
        tmp.unlink()
    else:
        tmp.replace(path)
    print("verified", name, flush=True)
    return dict(sha=value, key=key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["save", "pull"])
    mode = parser.parse_args().mode
    manifest = json.loads(MANIFEST.read_text()) if mode == "pull" else {}
    if mode == "save" and MANIFEST.exists():
        raise FileExistsError("already archived")
    data.WORK.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(lambda n: transfer(mode, n, manifest), FILES))
    seal(MANIFEST, dict(zip(FILES, results, strict=True)))


if __name__ == "__main__":
    main()

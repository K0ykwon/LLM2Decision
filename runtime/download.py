"""Fetch verified Qwen2.5-Instruct checkpoints with curl."""

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
MODELS = json.loads((ROOT / "models.json").read_text())


def verify(path, info):
    """Large weights use SHA-256. Metadata uses Git blob IDs."""
    if path.stat().st_size != info["size"]:
        return False
    if info["sha256"]:
        with path.open("rb") as stream:
            if hasattr(hashlib, "file_digest"):
                digest = hashlib.file_digest(stream, "sha256")
            else:
                digest = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            return digest.hexdigest() == info["sha256"]
    header = f"blob {info['size']}\0".encode()
    return hashlib.sha1(header + path.read_bytes()).hexdigest() == info["blobId"]


def fetch(job):
    key, name, info, directory = job
    target = directory / name
    target.parent.mkdir(exist_ok=True, parents=True)
    if target.exists():
        if verify(target, info):
            print(key, name, "verified", file=sys.stderr, flush=True)
            return
        raise FileExistsError(
            f"Integrity check failed for {target}. Move it aside first."
        )
    model = MODELS[key]
    url = f"https://huggingface.co/{model['repo']}/resolve/{model['rev']}/{name}"
    with TemporaryDirectory(dir=target.parent) as temp:
        part = Path(temp) / name
        print(key, name, "downloading", file=sys.stderr, flush=True)
        subprocess.run(
            [
                "curl",
                "-fLsS",
                "--max-time",
                "1500",
                "--retry",
                "2",
                url,
                "-o",
                str(part),
            ],
            check=True,
        )
        if not verify(part, info):
            raise ValueError(f"Unexpected contents for {url}")
        part.replace(target)
        print(key, name, "verified", file=sys.stderr, flush=True)


def download(key, cache_dir):
    """Resolve a pinned checkpoint into cache_dir/key and return that directory."""
    model = MODELS[key]
    directory = Path(cache_dir).expanduser().resolve() / key
    jobs = [(key, name, info, directory) for name, info in model["files"].items()]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, jobs))
    return directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keys", choices=MODELS, nargs="+")
    args = parser.parse_args()
    for key in dict.fromkeys(args.keys):
        download(key, ROOT / "raw")

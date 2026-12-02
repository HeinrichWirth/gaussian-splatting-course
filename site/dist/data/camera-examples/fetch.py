"""Recover the licensed camera examples, or verify the files already present.

Paths and source permissions are recorded in manifest.json. The only image
conversion here decodes existing GIF frames and saves their RGB pixels as PNG.
No simulated blur, noise or exposure is added to photographs.
"""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

ROOT = Path(__file__).resolve().parent


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(url: str) -> bytes:
    for attempt in range(3):
        try:
            request = Request(url, headers={
                "User-Agent": "GaussianSplattingCourse/1.0 "
                "(https://github.com/HeinrichWirth/gaussian-splatting-course)"
            })
            with urlopen(request, timeout=45) as response:
                return response.read()
        except HTTPError as error:
            if error.code != 429 or attempt == 2:
                raise
            value = error.headers.get("Retry-After", "30")
            delay = int(value) if value.isdigit() else 30
            if delay > 60:
                raise RuntimeError("The source requested a longer wait; retry later.") from error
            time.sleep(max(5, delay))
    raise RuntimeError("Download did not return a response")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Only check local images; no network requests")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    sources = manifest["sources"]
    gif_sources: dict[str, bytes] = {}
    total = 0
    for asset in manifest["assets"]:
        destination = (ROOT / asset["path"]).resolve()
        if not destination.is_relative_to(ROOT) or destination.suffix not in {".jpg", ".png"}:
            raise ValueError(f"Unexpected image destination: {asset['path']}")
        source = sources[asset["source_id"]]
        if destination.exists():
            data = destination.read_bytes()
        elif args.verify:
            raise FileNotFoundError(destination)
        else:
            processing = asset["processing"]
            if processing["kind"] == "lossless-frame-extraction":
                key = asset["source_id"]
                if key not in gif_sources:
                    original = download(source["original_url"])
                    if sha256(original) != source["original_sha256"]:
                        raise ValueError(f"Source GIF has changed: {key}")
                    gif_sources[key] = original
                with Image.open(BytesIO(gif_sources[key])) as frames:
                    frames.seek(processing["source_frame_index"])
                    frame = frames.convert("RGB")
                    buffer = BytesIO()
                    frame.save(buffer, format="PNG", optimize=True)
                    data = buffer.getvalue()
            else:
                data = download(processing.get("download_url", source["original_url"]))
            if sha256(data) != asset["sha256"]:
                raise ValueError(f"Recovered bytes differ from the recorded file: {asset['id']}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            time.sleep(2)
        if sha256(data) != asset["sha256"] or len(data) != asset["bytes"]:
            raise ValueError(f"Checksum or size mismatch: {asset['id']}")
        with Image.open(BytesIO(data)) as image:
            if list(image.size) != asset["dimensions_px"]:
                raise ValueError(f"Dimension mismatch: {asset['id']}")
            image.verify()
        total += len(data)
    print(f"Verified {len(manifest['assets'])} photographs/frames: {total:,} bytes")


if __name__ == "__main__":
    main()

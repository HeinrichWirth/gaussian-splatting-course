"""Restore original OpenCV sample bytes, checking the pinned SHA-256 manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


def restore(data_dir, verify_only=False):
    data_dir = Path(data_dir).resolve()
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    source = manifest["source"]
    files = list(manifest["assets"]) + [{
        "path": source["license_file"], "url": source["license_url"],
        "sha256": source["license_sha256"],
    }]
    for record in files:
        path = (data_dir / record["path"]).resolve()
        if not path.is_relative_to(data_dir):
            raise ValueError("A manifest path leaves the data directory")
        if path.exists():
            content = path.read_bytes()
        elif verify_only:
            raise FileNotFoundError(f"Missing source file: {record['path']}")
        else:
            if not record["url"].startswith("https://"):
                raise ValueError("Source downloads require HTTPS")
            with urlopen(record["url"], timeout=60) as response:
                content = response.read()
        if (hashlib.sha256(content).hexdigest() != record["sha256"]
                or ("bytes" in record and len(content) != record["bytes"])):
            raise ValueError(f"Source checksum differs: {record['path']}")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        print(f"Verified {record['path']}")
    print(f"{len(manifest['assets'])} original photographs and the OpenCV license match the pinned source.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check local files without network access")
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent,
                        help="Directory containing manifest.json")
    args = parser.parse_args()
    restore(args.data, args.verify)


if __name__ == "__main__":
    main()

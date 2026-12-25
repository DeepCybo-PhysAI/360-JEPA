import argparse
import hashlib
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

INDEX = Path(__file__).with_name("85k.tsv")
DIGEST = "bde7dbc7025a927d439147cb4a95bb273e5eac5777c3938f3d114ccd96570c2c"


def inventory():
    raw = INDEX.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected inventory checksum")
    rows = [line.split("\t") for line in raw.decode().splitlines()]
    counts = Counter(key.split("/")[0] for key, _ in rows)
    if len({key for key, _ in rows}) != 85000:
        raise ValueError("Expected 85000 distinct paths")
    print(dict(counts))
    return rows


def resolve(item, root, output, verify):
    key, digest = item
    path = root / key
    if not path.is_file():
        source, *parts = Path(key).parts
        if source == "sun360":
            path = root / "SUN360" / "train" / parts[-1]
        elif source == "structured3d":
            scene, room, _, _ = parts
            path = (
                root
                / "Structured3D"
                / scene
                / "2D_rendering"
                / room
                / "panorama/full/rgb_rawlight.png"
            )
        elif source == "Holo360D":
            path = root / source / parts[0] / parts[-1]
        if not path.is_file():
            raise FileNotFoundError(f"Could not resolve {key} under {root}")
    if verify and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Source checksum mismatch: {key}")
    try:
        return os.path.relpath(path, output.parent)
    except ValueError:
        # Windows cannot express paths relative to a different drive or UNC share.
        if os.name != "nt":
            raise
        return str(path.absolute())


def main():
    p = argparse.ArgumentParser(description='Resolve the ordered training inventory against user-supplied panoramas.')
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("data/train85k.txt"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--skip-hash", action="store_true")
    a = p.parse_args()
    rows = inventory()

    def one(row):
        return resolve(row, a.data_root, a.output, not a.skip_hash)

    with ThreadPoolExecutor(a.workers) as pool:
        paths = list(pool.map(one, rows))
    a.output.parent.mkdir(exist_ok=True, parents=True)
    tmp = a.output.with_suffix(".txt.partial")
    tmp.write_text("\n".join(paths) + "\n", encoding="utf8")
    tmp.replace(a.output)
    print(a.output, len(paths))


if __name__ == "__main__":
    main()

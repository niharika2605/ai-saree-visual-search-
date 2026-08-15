"""Download saree images, create SigLIP embeddings, and save a FAISS index."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.embeddings import DEFAULT_MODEL_NAME, SigLIPEmbedder  # noqa: E402
from src.index import build_index, save_index_and_metadata  # noqa: E402

REQUIRED_COLUMNS = [
    "Name",
    "SKU",
    "Stock",
    "Retail Price",
    "Discounted Price",
    "image_url",
    "Website Link",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / "byrappa_tejas_31july.csv")
    parser.add_argument("--images-dir", type=Path, default=PROJECT_ROOT / "data" / "images")
    parser.add_argument("--index-dir", type=Path, default=PROJECT_ROOT / "data" / "index")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=16, help="Lower this if CPU RAM is limited.")
    parser.add_argument("--timeout", type=float, default=20.0)
    return parser.parse_args()


def validate_dataset(csv_path: Path) -> pd.DataFrame:
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    dataframe = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    missing = [column for column in REQUIRED_COLUMNS if column not in dataframe.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}. Found: {dataframe.columns.tolist()}")
    return dataframe


def image_filename(sku: str, url: str) -> str:
    """Use SKU plus a URL digest: stable, safe, and collision-resistant."""
    safe_sku = "".join(char if char.isalnum() or char in "-_" else "_" for char in sku)
    suffix = Path(urlparse(url).path).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}:
        suffix = ".img"
    return f"{safe_sku}_{hashlib.sha256(url.encode('utf-8')).hexdigest()[:16]}{suffix}"


def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:
        return False


def download_image(session: requests.Session, url: str, destination: Path, timeout: float) -> str | None:
    """Return None on success, otherwise an error string; never leave partial files."""
    if destination.exists() and is_valid_image(destination):
        return None
    destination.unlink(missing_ok=True)
    temporary = destination.with_suffix(".part")
    try:
        response = session.get(url, stream=True, timeout=timeout)
        response.raise_for_status()
        content_type = response.headers.get("content-type", "")
        if not content_type.startswith("image/"):
            return f"Unexpected content type: {content_type or 'missing'}"
        with temporary.open("wb") as file_handle:
            for chunk in response.iter_content(chunk_size=1024 * 128):
                if chunk:
                    file_handle.write(chunk)
        if not is_valid_image(temporary):
            return "Downloaded file is not a valid image"
        temporary.replace(destination)
        return None
    except requests.RequestException as error:
        return f"HTTP download failed: {error}"
    except OSError as error:
        return f"File write failed: {error}"
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    args = parse_args()
    args.csv = args.csv.resolve()
    args.images_dir = args.images_dir.resolve()
    args.index_dir = args.index_dir.resolve()
    dataframe = validate_dataset(args.csv)
    args.images_dir.mkdir(parents=True, exist_ok=True)
    args.index_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loaded {len(dataframe)} products from {args.csv.name}")

    session = requests.Session()
    session.headers.update({"User-Agent": "saree-visual-search-indexer/1.0"})
    usable: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    cached_count = 0
    started = time.monotonic()

    for row_number, row in enumerate(tqdm(dataframe.to_dict("records"), desc="Downloading images"), start=1):
        url = row["image_url"].strip()
        if not url:
            failures.append({"row": str(row_number), "SKU": row["SKU"], "image_url": url, "error": "Empty image_url"})
            continue
        path = args.images_dir / image_filename(row["SKU"], url)
        already_cached = path.exists() and is_valid_image(path)
        error = download_image(session, url, path, args.timeout)
        if error:
            failures.append({"row": str(row_number), "SKU": row["SKU"], "image_url": url, "error": error})
            continue
        cached_count += int(already_cached)
        # Keep source metadata exactly as named in the source CSV plus a local image path.
        usable.append({**row, "local_image_path": str(path.relative_to(PROJECT_ROOT))})

    failures_path = args.index_dir / "download_failures.json"
    failures_path.write_text(json.dumps(failures, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not usable:
        raise RuntimeError(
            "No valid images were available; no index was created. "
            f"Download diagnostics were saved to {failures_path}."
        )
    print(f"Images ready: {len(usable)} | reused from cache: {cached_count} | failed: {len(failures)}")

    embedder = SigLIPEmbedder(model_name=args.model)
    print(f"Embedding on {embedder.device} with {args.model}")
    paths = [PROJECT_ROOT / entry["local_image_path"] for entry in usable]
    embeddings = embedder.embed_paths(paths, batch_size=args.batch_size)
    index = build_index(embeddings)
    index_path, metadata_path = save_index_and_metadata(index, usable, args.index_dir)

    elapsed = time.monotonic() - started
    print(f"Saved {index.ntotal} vectors to {index_path}")
    print(f"Saved aligned metadata to {metadata_path}")
    print(f"Saved {len(failures)} download failures to {failures_path}")
    print(f"Completed in {elapsed:.1f}s")


if __name__ == "__main__":
    main()

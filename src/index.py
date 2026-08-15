"""FAISS index persistence for normalized visual embeddings."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

import faiss
import numpy as np


def build_index(embeddings: np.ndarray) -> faiss.Index:
    """Build an exact cosine-similarity index over L2-normalized float32 vectors."""
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("Embeddings must be a non-empty 2D array.")
    vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
    faiss.normalize_L2(vectors)  # Defensive normalization before IndexFlatIP.
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save_index_and_metadata(
    index: faiss.Index, metadata: Sequence[dict[str, Any]], output_dir: Path
) -> tuple[Path, Path]:
    """Atomically write index.faiss and metadata.json; row positions always align."""
    if index.ntotal != len(metadata):
        raise ValueError("Index vector count and metadata count must match.")

    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "saree_visual.faiss"
    metadata_path = output_dir / "saree_metadata.json"

    # FAISS writes to a path, so use a sibling temporary file then replace.
    with tempfile.NamedTemporaryFile(dir=output_dir, suffix=".faiss", delete=False) as handle:
        temp_index_path = Path(handle.name)
    try:
        faiss.write_index(index, str(temp_index_path))
        os.replace(temp_index_path, index_path)
    finally:
        temp_index_path.unlink(missing_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output_dir, suffix=".json", delete=False
    ) as handle:
        json.dump(list(metadata), handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        temp_metadata_path = Path(handle.name)
    try:
        os.replace(temp_metadata_path, metadata_path)
    finally:
        temp_metadata_path.unlink(missing_ok=True)

    return index_path, metadata_path


def load_index(index_path: Path | str) -> faiss.Index:
    """Load a FAISS index from disk."""
    path = Path(index_path)
    if not path.is_file():
        raise FileNotFoundError(f"FAISS index file not found: {path}")
    return faiss.read_index(str(path))


def load_metadata(metadata_path: Path | str) -> list[dict[str, Any]]:
    """Load aligned JSON metadata from disk."""
    path = Path(metadata_path)
    if not path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Metadata file must contain a list of records, got {type(data).__name__}")
    return data


def load_index_and_metadata(
    index_path: Path | str,
    metadata_path: Path | str,
) -> tuple[faiss.Index, list[dict[str, Any]]]:
    """Load FAISS index and metadata, validating that row counts match exactly."""
    index = load_index(index_path)
    metadata = load_metadata(metadata_path)
    if index.ntotal != len(metadata):
        raise ValueError(
            f"FAISS index vector count ({index.ntotal}) does not match metadata count ({len(metadata)})."
        )
    return index, metadata


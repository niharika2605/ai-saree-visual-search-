"""Visual similarity search engine for sarees using SigLIP embeddings and FAISS."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from PIL import Image

from src.embeddings import DEFAULT_MODEL_NAME, SigLIPEmbedder
from src.index import load_index_and_metadata

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INDEX_PATH = PROJECT_ROOT / "data" / "index" / "saree_visual.faiss"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "data" / "index" / "saree_metadata.json"

REQUIRED_RESULT_KEYS = [
    "rank",
    "similarity_score",
    "Name",
    "SKU",
    "Stock",
    "Retail Price",
    "Discounted Price",
    "image_url",
    "Website Link",
    "local_image_path",
]


class VisualSearchEngine:
    """Performs visual similarity search across indexed sarees using SigLIP and FAISS."""

    def __init__(
        self,
        index_path: Path | str = DEFAULT_INDEX_PATH,
        metadata_path: Path | str = DEFAULT_METADATA_PATH,
        embedder: SigLIPEmbedder | None = None,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str | None = None,
    ) -> None:
        self.index_path = Path(index_path).resolve()
        self.metadata_path = Path(metadata_path).resolve()

        if not self.index_path.is_file():
            raise FileNotFoundError(f"FAISS index file not found at: {self.index_path}")
        if not self.metadata_path.is_file():
            raise FileNotFoundError(f"Metadata file not found at: {self.metadata_path}")

        # Load index and metadata, validating that vector count equals metadata count
        self.index, self.metadata = load_index_and_metadata(
            self.index_path, self.metadata_path
        )
        self.embedder = embedder or SigLIPEmbedder(model_name=model_name, device=device)
        logger.info(
            "VisualSearchEngine initialized with %d indexed items (dim=%d).",
            self.index.ntotal,
            self.index.d,
        )

    def search(
        self,
        query_image: str | Path | Image.Image,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Search for top_k visually similar sarees given a query image path or PIL Image.

        Returns a list of dictionaries with rank, similarity_score, and metadata fields.
        """
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        k = min(top_k, self.index.ntotal)
        if k == 0:
            return []

        # Validate and embed query image
        try:
            query_vector = self.embedder.embed_image(query_image)
        except (FileNotFoundError, TypeError):
            raise
        except Exception as err:
            raise ValueError(f"Failed to process query image: {err}") from err

        # Ensure float32 contiguous array with defensive L2 normalization
        query_vector = np.ascontiguousarray(query_vector, dtype=np.float32)
        faiss.normalize_L2(query_vector)

        # Search the FAISS index (Inner Product search = Cosine similarity for unit vectors)
        scores, indices = self.index.search(query_vector, k)

        results: list[dict[str, Any]] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0 or idx >= len(self.metadata):
                continue
            item = dict(self.metadata[idx])
            result = {
                "rank": rank,
                "similarity_score": float(score),
                "Name": item.get("Name", ""),
                "SKU": item.get("SKU", ""),
                "Stock": item.get("Stock", ""),
                "Retail Price": item.get("Retail Price", ""),
                "Discounted Price": item.get("Discounted Price", ""),
                "image_url": item.get("image_url", ""),
                "Website Link": item.get("Website Link", ""),
                "local_image_path": item.get("local_image_path", ""),
            }
            results.append(result)

        return results


def search_visual(
    query_image: str | Path | Image.Image,
    top_k: int = 5,
    index_path: Path | str = DEFAULT_INDEX_PATH,
    metadata_path: Path | str = DEFAULT_METADATA_PATH,
) -> list[dict[str, Any]]:
    """Convenience function to perform visual search with default engine configuration."""
    engine = VisualSearchEngine(index_path=index_path, metadata_path=metadata_path)
    return engine.search(query_image=query_image, top_k=top_k)

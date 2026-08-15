"""AI-Agent Tool Layer for Visual Saree Similarity Search.

Exposes visual similarity search over indexed sarees as a robust,
JSON-serializable callable function designed for LLM / AI-agent workflows.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PIL import Image

from src.search import VisualSearchEngine

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Cached singleton instance of VisualSearchEngine
_GLOBAL_ENGINE: VisualSearchEngine | None = None


def get_search_engine() -> VisualSearchEngine:
    """Retrieve or lazily initialize the shared VisualSearchEngine instance."""
    global _GLOBAL_ENGINE
    if _GLOBAL_ENGINE is None:
        logger.info("Initializing global VisualSearchEngine for AI tools...")
        _GLOBAL_ENGINE = VisualSearchEngine()
    return _GLOBAL_ENGINE


def reset_search_engine() -> None:
    """Reset global search engine instance (primarily for testing)."""
    global _GLOBAL_ENGINE
    _GLOBAL_ENGINE = None


def _resolve_image_path(query_image_path: str | Path) -> Path | None:
    """Resolve an image path against absolute path or workspace root."""
    path_obj = Path(query_image_path)
    if path_obj.is_file():
        return path_obj.resolve()

    candidate = (PROJECT_ROOT / path_obj).resolve()
    if candidate.is_file():
        return candidate

    return None


def visual_search(
    query_image_path: str,
    top_k: int = 5,
    engine: VisualSearchEngine | None = None,
) -> dict[str, Any]:
    """Search for visually similar sarees given a query image path.

    Args:
        query_image_path: Absolute or workspace-relative path to the query saree image.
        top_k: Number of most similar sarees to retrieve (default: 5).
        engine: Optional custom VisualSearchEngine instance (uses singleton if None).

    Returns:
        A structured JSON-serializable dictionary containing:
            - "success" (bool): Whether the search succeeded.
            - "query_image_path" (str): Resolved path to the query image.
            - "total_results" (int): Count of results returned.
            - "results" (list[dict]): Top-k matched sarees with metadata and similarity scores.
            - "error" (str | None): Error description if unsuccessful, else None.
    """
    # 1. Parameter Validation
    if not isinstance(query_image_path, (str, Path)) or not str(query_image_path).strip():
        return {
            "success": False,
            "query_image_path": str(query_image_path) if query_image_path else "",
            "total_results": 0,
            "results": [],
            "error": "query_image_path must be a non-empty string or Path.",
        }

    if not isinstance(top_k, int) or top_k < 1:
        return {
            "success": False,
            "query_image_path": str(query_image_path),
            "total_results": 0,
            "results": [],
            "error": f"top_k must be a positive integer >= 1, got {top_k}.",
        }

    # 2. Path Resolution & Existence Check
    resolved_path = _resolve_image_path(query_image_path)
    if resolved_path is None:
        return {
            "success": False,
            "query_image_path": str(query_image_path),
            "total_results": 0,
            "results": [],
            "error": f"Image file not found: '{query_image_path}'. Please provide a valid local image path.",
        }

    # 3. Image File Integrity Check
    try:
        with Image.open(resolved_path) as img:
            img.verify()
    except Exception as err:
        return {
            "success": False,
            "query_image_path": str(resolved_path),
            "total_results": 0,
            "results": [],
            "error": f"Invalid or unreadable image file at '{resolved_path}': {err}",
        }

    # 4. Execute Search
    try:
        search_engine = engine or get_search_engine()
        raw_results = search_engine.search(query_image=resolved_path, top_k=top_k)
    except Exception as err:
        logger.exception("Error during visual search execution: %s", err)
        return {
            "success": False,
            "query_image_path": str(resolved_path),
            "total_results": 0,
            "results": [],
            "error": f"Search execution failed: {err}",
        }

    # 5. Format JSON-serializable results with explicit type casting
    formatted_results: list[dict[str, Any]] = []
    for item in raw_results:
        formatted_results.append(
            {
                "rank": int(item.get("rank", len(formatted_results) + 1)),
                "similarity_score": round(float(item.get("similarity_score", 0.0)), 4),
                "Name": str(item.get("Name", "")),
                "SKU": str(item.get("SKU", "")),
                "Stock": str(item.get("Stock", "")),
                "Retail Price": str(item.get("Retail Price", "")),
                "Discounted Price": str(item.get("Discounted Price", "")),
                "image_url": str(item.get("image_url", "")),
                "Website Link": str(item.get("Website Link", "")),
                "local_image_path": str(item.get("local_image_path", "")).replace("\\", "/"),
            }
        )

    return {
        "success": True,
        "query_image_path": str(resolved_path).replace("\\", "/"),
        "total_results": len(formatted_results),
        "results": formatted_results,
        "error": None,
    }


# Standard JSON tool definition schema for AI Agent Function Calling (LangChain / Gemini / OpenAI compatible)
VISUAL_SEARCH_TOOL_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "visual_search",
        "description": "Perform visual similarity search to find matching sarees based on an input query image. Returns top-k matching sarees with rank, similarity score, price, SKU, product name, and catalog metadata.",
        "parameters": {
            "type": "object",
            "properties": {
                "query_image_path": {
                    "type": "string",
                    "description": "The local file path or workspace-relative path to the saree query image (e.g., 'data/images/QS204820_8fcdf868f8fba379.webp').",
                },
                "top_k": {
                    "type": "integer",
                    "description": "The number of visually similar saree matches to return. Default is 5.",
                    "default": 5,
                },
            },
            "required": ["query_image_path"],
        },
    },
}

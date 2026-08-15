"""Test visual similarity search on an existing indexed saree image."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.index import load_metadata  # noqa: E402
from src.search import VisualSearchEngine  # noqa: E402


def main() -> None:
    metadata_path = PROJECT_ROOT / "data" / "index" / "saree_metadata.json"
    index_path = PROJECT_ROOT / "data" / "index" / "saree_visual.faiss"

    print(f"Loading metadata from: {metadata_path}")
    metadata = load_metadata(metadata_path)
    if not metadata:
        raise RuntimeError("Metadata is empty, cannot perform test.")

    # 1. Select one of the existing indexed local images
    sample_item = metadata[0]
    local_rel_path = sample_item["local_image_path"]
    query_image_path = PROJECT_ROOT / local_rel_path

    if not query_image_path.is_file():
        raise FileNotFoundError(f"Sample query image not found: {query_image_path}")

    print(f"\n=======================================================")
    print(f"Query Image: {query_image_path.name}")
    print(f"Product Name: {sample_item.get('Name')}")
    print(f"Product SKU:  {sample_item.get('SKU')}")
    print(f"Relative Path: {local_rel_path}")
    print(f"=======================================================\n")

    # Initialize Visual Search Engine
    print("Initializing VisualSearchEngine...")
    engine = VisualSearchEngine(index_path=index_path, metadata_path=metadata_path)

    # 2 & 3. Search for top 5 visually similar sarees
    print("Searching for top 5 visually similar sarees...\n")
    results = engine.search(query_image=query_image_path, top_k=5)

    # 4. Print rank, similarity score, product name and local image path
    print(f"{'Rank':<6} {'Score':<8} {'SKU':<12} {'Price':<8} {'Name':<45} {'Image Path'}")
    print("-" * 110)
    for res in results:
        print(
            f"{res['rank']:<6} "
            f"{res['similarity_score']:<8.4f} "
            f"{res['SKU']:<12} "
            f"Rs.{res['Discounted Price']:<5} "
            f"{res['Name'][:43]:<45} "
            f"{res['local_image_path']}"
        )

    # 5. Verify that the query image itself appears as rank 1 (or very close)
    assert len(results) > 0, "No search results returned!"
    top_1 = results[0]
    print("\n----------------- Verification -----------------")
    print(f"Rank 1 SKU: {top_1['SKU']} (Expected: {sample_item['SKU']})")
    print(f"Rank 1 Similarity: {top_1['similarity_score']:.4f} (Expected: ~1.0000)")

    if top_1["SKU"] == sample_item["SKU"] and top_1["similarity_score"] >= 0.99:
        print(" SUCCESS: Query image correctly retrieved at Rank 1 with exact similarity match!")
    else:
        print("  Query image was not exact rank 1 with >0.99 similarity. Checking if in top results...")
        found_rank = next((r["rank"] for r in results if r["SKU"] == sample_item["SKU"]), None)
        if found_rank is not None:
            print(f" Query image found at rank {found_rank}.")
        else:
            raise AssertionError(f"Query image {sample_item['SKU']} was not found in top {len(results)} results.")

    print("\nVisual similarity search test completed successfully.")


if __name__ == "__main__":
    main()

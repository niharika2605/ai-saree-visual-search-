"""Test script for the AI Agent Visual Search Tool Layer (src/tools.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.index import load_metadata  # noqa: E402
from src.tools import VISUAL_SEARCH_TOOL_SPEC, visual_search  # noqa: E402


def main() -> None:
    print("=" * 80)
    print("TESTING AI AGENT TOOL LAYER: visual_search()")
    print("=" * 80)

    # 1. Load metadata to select a valid sample image
    metadata_path = PROJECT_ROOT / "data" / "index" / "saree_metadata.json"
    metadata = load_metadata(metadata_path)
    if not metadata:
        raise RuntimeError("Metadata is empty, cannot proceed with tool test.")

    sample_item = metadata[0]
    query_image_rel = sample_item["local_image_path"]
    expected_sku = sample_item["SKU"]

    print(f"\n1. Testing valid query image:")
    print(f"   Query SKU:        {expected_sku}")
    print(f"   Query Product:    {sample_item.get('Name')}")
    print(f"   Query Image Path: {query_image_rel}")

    # 2. Call visual_search() exactly as an AI agent would
    print("\n2. Executing visual_search(query_image_path, top_k=5)...")
    response = visual_search(query_image_path=query_image_rel, top_k=5)

    # 3. Verify JSON serializability
    print("\n3. Verifying JSON serializability...")
    try:
        json_output = json.dumps(response, indent=2)
        print("   SUCCESS: Response is 100% JSON serializable.")
    except Exception as err:
        raise AssertionError(f"Response is NOT JSON serializable: {err}")

    # 4. Print the returned structured result
    print("\n4. Structured Agent Response:")
    print("-" * 80)
    print(json_output)
    print("-" * 80)

    # 5. Assertions on the response structure and results
    print("\n5. Verifying Response Assertions:")
    assert response["success"] is True, f"Expected success=True, got {response['success']}"
    assert response["error"] is None, f"Expected error=None, got {response['error']}"
    assert response["total_results"] == 5, f"Expected total_results=5, got {response['total_results']}"
    assert len(response["results"]) == 5, f"Expected 5 results, got {len(response['results'])}"
    print("   [PASSED] success=True, total_results=5, results count=5")

    # 6. Verify Rank 1 exact self-match
    rank_1 = response["results"][0]
    print(f"\n6. Verifying Rank 1 Self-Retrieval:")
    print(f"   Rank 1 SKU:        {rank_1['SKU']} (Expected: {expected_sku})")
    print(f"   Rank 1 Similarity: {rank_1['similarity_score']:.4f} (Expected: ~1.0000)")
    assert rank_1["SKU"] == expected_sku, f"Expected SKU {expected_sku}, got {rank_1['SKU']}"
    assert rank_1["similarity_score"] >= 0.999, f"Expected similarity >= 0.999, got {rank_1['similarity_score']}"
    print("   [PASSED] Rank 1 is exact query image with score ~1.0000")

    # 7. Verify all required keys in each result
    required_keys = [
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
    for r in response["results"]:
        for key in required_keys:
            assert key in r, f"Missing required key '{key}' in result item"
    print("   [PASSED] All required metadata fields present in all 5 result items")

    # 8. Test Error Handling
    print("\n7. Testing Error Handling:")

    # Case A: Non-existent image path
    invalid_path_res = visual_search("non_existent_saree_image.webp")
    assert invalid_path_res["success"] is False
    assert invalid_path_res["total_results"] == 0
    assert "not found" in invalid_path_res["error"].lower()
    print("   [PASSED] Non-existent file handled gracefully with structured error:")
    print(f"            Error: '{invalid_path_res['error']}'")

    # Case B: Invalid top_k
    invalid_k_res = visual_search(query_image_rel, top_k=0)
    assert invalid_k_res["success"] is False
    assert "top_k" in invalid_k_res["error"].lower()
    print("   [PASSED] Invalid top_k handled gracefully with structured error:")
    print(f"            Error: '{invalid_k_res['error']}'")

    # 9. Verify Tool Spec definition
    assert VISUAL_SEARCH_TOOL_SPEC["function"]["name"] == "visual_search"
    print("\n8. Tool Spec Definition Verified:")
    print(f"   Tool Name: {VISUAL_SEARCH_TOOL_SPEC['function']['name']}")
    print(f"   Parameters: {list(VISUAL_SEARCH_TOOL_SPEC['function']['parameters']['properties'].keys())}")

    print("\n" + "=" * 80)
    print(" ALL AGENT TOOL TESTS PASSED SUCCESSFULLY!")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()

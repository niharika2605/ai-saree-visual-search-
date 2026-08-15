"""Test script for the LLM Visual Saree Search Agent Layer (src/agent.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure UTF-8 console output on Windows
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import SareeVisualAgent  # noqa: E402
from src.index import load_metadata  # noqa: E402


def main() -> None:
    print("=" * 80)
    print("TESTING LLM VISUAL SAREE SEARCH AGENT LAYER (src/agent.py)")
    print("=" * 80)

    # Load metadata to get a sample indexed saree
    metadata_path = PROJECT_ROOT / "data" / "index" / "saree_metadata.json"
    metadata = load_metadata(metadata_path)
    if not metadata:
        raise RuntimeError("Metadata is empty, cannot proceed with agent test.")

    sample_saree = metadata[0]
    sample_image_rel = sample_saree["local_image_path"]
    expected_sku = sample_saree["SKU"]
    expected_name = sample_saree["Name"]

    agent = SareeVisualAgent()
    print(f"\nAgent initialized (Provider: {agent.provider}, Model: {agent.model_name})")

    # =========================================================================
    # Test 1: Natural Language Visual Search Query with Valid Image
    # =========================================================================
    user_prompt = "Find sarees visually similar to this image and show me the top 5 options."
    print(f"\n--- TEST 1: Natural Language Query with Valid Image ---")
    print(f"User Message:       '{user_prompt}'")
    print(f"Query Image Path:   '{sample_image_rel}'")

    response_1 = agent.run(user_message=user_prompt, query_image_path=sample_image_rel, top_k=5)

    print("\nAgent Output:")
    print("-" * 80)
    print(response_1["response_text"])
    print("-" * 80)

    # Verify response structure
    assert response_1["success"] is True, "Expected success=True"
    assert response_1["tool_called"] == "visual_search", f"Expected tool_called='visual_search', got {response_1['tool_called']}"
    assert response_1["tool_input"] is not None, "Expected tool_input to be recorded"
    assert response_1["tool_output"] is not None, "Expected tool_output to be recorded"
    assert response_1["tool_output"]["total_results"] == 5, f"Expected 5 results, got {response_1['tool_output']['total_results']}"

    # Verify that response text contains data grounded in the tool output
    assert expected_sku in response_1["response_text"], f"Expected query SKU '{expected_sku}' in response text"
    tool_results = response_1["tool_output"]["results"]
    for item in tool_results[:3]:
        assert item["SKU"] in response_1["response_text"], f"Expected SKU {item['SKU']} in response text"
        assert item["Name"] in response_1["response_text"], f"Expected Product Name {item['Name']} in response text"

    print("   [PASSED] Test 1: Agent invoked visual_search tool and grounded response text.")

    # =========================================================================
    # Test 2: Natural Language Query without Image Supplied
    # =========================================================================
    print(f"\n--- TEST 2: Query without Image Supplied ---")
    no_img_prompt = "Can you show me your most popular pink sarees?"
    print(f"User Message: '{no_img_prompt}'")

    response_2 = agent.run(user_message=no_img_prompt, query_image_path=None)

    print("\nAgent Output:")
    print("-" * 80)
    print(response_2["response_text"])
    print("-" * 80)

    assert response_2["success"] is True
    assert response_2["tool_called"] is None
    assert "image" in response_2["response_text"].lower()
    print("   [PASSED] Test 2: Agent gracefully prompts user to provide an image.")

    # =========================================================================
    # Test 3: Query with Invalid / Non-Existent Image Path
    # =========================================================================
    print(f"\n--- TEST 3: Query with Invalid Image Path ---")
    bad_img_prompt = "Find sarees similar to this."
    bad_path = "non_existent_saree_photo.webp"
    print(f"User Message:     '{bad_img_prompt}'")
    print(f"Query Image Path: '{bad_path}'")

    response_3 = agent.run(user_message=bad_img_prompt, query_image_path=bad_path)

    print("\nAgent Output:")
    print("-" * 80)
    print(response_3["response_text"])
    print("-" * 80)

    assert response_3["success"] is False
    assert response_3["tool_called"] == "visual_search"
    assert "not found" in response_3["response_text"].lower() or "error" in response_3["response_text"].lower()
    print("   [PASSED] Test 3: Agent gracefully handled invalid image path with clear error message.")

    # =========================================================================
    # Test 4: JSON Serializability of Agent Responses
    # =========================================================================
    print(f"\n--- TEST 4: Verifying JSON Serializability ---")
    json_1 = json.dumps(response_1, indent=2)
    json_2 = json.dumps(response_2, indent=2)
    json_3 = json.dumps(response_3, indent=2)
    assert len(json_1) > 0 and len(json_2) > 0 and len(json_3) > 0
    print("   [PASSED] Test 4: All agent responses are 100% JSON serializable.")

    print("\n" + "=" * 80)
    print(" ALL AGENT TESTS PASSED SUCCESSFULLY!")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()

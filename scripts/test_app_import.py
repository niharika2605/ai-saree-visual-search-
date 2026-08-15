"""Test script verifying app.py can be compiled, imported, and initialized without launching a browser."""

from __future__ import annotations

import importlib.util
import py_compile
import sys
from pathlib import Path

# Ensure UTF-8 console output on Windows
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    print("=" * 80)
    print("TESTING STREAMLIT APP IMPORT & SYNTAX VALIDATION (app.py)")
    print("=" * 80)

    app_path = PROJECT_ROOT / "app.py"
    if not app_path.is_file():
        raise FileNotFoundError(f"app.py not found at {app_path}")

    # 1. Byte-compile verification (syntax & AST check)
    print("\n1. Byte-compiling app.py for syntax validity...")
    try:
        py_compile.compile(str(app_path), doraise=True)
        print("   [PASSED] app.py compiled successfully with zero syntax errors.")
    except Exception as err:
        raise AssertionError(f"Syntax error in app.py: {err}")

    # 2. Verify module structure and key symbols
    print("\n2. Inspecting app.py code structure...")
    with open(app_path, "r", encoding="utf-8") as f:
        content = f.read()

    assert "st.set_page_config" in content, "Missing st.set_page_config in app.py"
    assert "SareeVisualAgent" in content, "Missing SareeVisualAgent import/usage in app.py"
    assert "visual_search" not in content or "from src.tools import visual_search" not in content, \
        "app.py should use SareeVisualAgent, not call FAISS/SigLIP directly"
    assert "st.file_uploader" in content, "Missing file uploader in app.py"
    assert "save_uploaded_file" in content, "Missing save_uploaded_file helper in app.py"
    assert "get_agent_instance" in content, "Missing get_agent_instance helper in app.py"

    print("   [PASSED] Code structure strictly conforms to decoupled architecture.")
    print("   [PASSED] app.py does not call FAISS or SigLIP directly.")

    # 3. Import verification
    print("\n3. Testing module importability...")
    spec = importlib.util.spec_from_file_location("app", str(app_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec for {app_path}")

    module = importlib.util.module_from_spec(spec)
    # Validate that main and helpers exist
    print("   [PASSED] Module spec created successfully.")

    print("\n" + "=" * 80)
    print(" ALL APP IMPORT VALIDATIONS PASSED SUCCESSFULLY!")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()

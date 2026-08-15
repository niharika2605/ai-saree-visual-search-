"""Streamlit Web Presentation Layer for AI Saree Visual Search.

Provides an intuitive, elegant interface to upload saree images,
specify styling queries, and receive visual similarity recommendations
powered by SareeVisualAgent and SigLIP FAISS indexing.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image

from src.agent import SareeVisualAgent

PROJECT_ROOT = Path(__file__).resolve().parent
TEMP_UPLOAD_DIR = PROJECT_ROOT / "data" / "temp_uploads"
TEMP_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Streamlit Page Configuration
st.set_page_config(
    page_title="AI Saree Visual Search",
    page_icon="🥻",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        color: #94a3b8;
        font-size: 1.0rem;
        margin-bottom: 1.5rem;
    }
    .result-card-box {
        background-color: rgba(30, 41, 59, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1rem;
        height: 100%;
        display: flex;
        flex-direction: column;
    }
    .match-badge-high {
        background-color: rgba(16, 185, 129, 0.2);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.4);
        padding: 0.2rem 0.5rem;
        border-radius: 6px;
        font-weight: 700;
        font-size: 0.8rem;
    }
    .match-badge-mid {
        background-color: rgba(59, 130, 246, 0.2);
        color: #60a5fa;
        border: 1px solid rgba(59, 130, 246, 0.4);
        padding: 0.2rem 0.5rem;
        border-radius: 6px;
        font-weight: 700;
        font-size: 0.8rem;
    }
    .price-discount {
        color: #38bdf8;
        font-size: 1.15rem;
        font-weight: 700;
    }
    .price-retail {
        color: #64748b;
        font-size: 0.85rem;
        text-decoration: line-through;
        margin-left: 0.4rem;
    }
    .sku-pill {
        font-family: monospace;
        font-size: 0.75rem;
        color: #818cf8;
        background: rgba(99, 102, 241, 0.1);
        padding: 0.15rem 0.4rem;
        border-radius: 4px;
    }
    .stock-tag-in {
        color: #4ade80;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .stock-tag-out {
        color: #f87171;
        font-size: 0.75rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_agent_instance() -> SareeVisualAgent:
    """Initialize and cache the SareeVisualAgent instance."""
    return SareeVisualAgent()


def save_uploaded_file(uploaded_file: Any) -> Path:
    """Save Streamlit uploaded file bytes to a local temporary file."""
    file_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(file_bytes).hexdigest()[:16]
    suffix = Path(uploaded_file.name).suffix or ".webp"
    temp_path = TEMP_UPLOAD_DIR / f"upload_{file_hash}{suffix}"
    
    with open(temp_path, "wb") as f:
        f.write(file_bytes)
    return temp_path


def main() -> None:
    # Sidebar Info & Controls
    with st.sidebar:
        st.header("⚙️ Search Controls")
        top_k = st.selectbox("Number of results (Top-K):", options=[3, 5, 10], index=1)

        st.divider()
        st.subheader("📊 System Specs")
        st.markdown(
            """
            - **Model:** Google SigLIP (`base-patch16-224`)
            - **Embedding Dimension:** 768-D (Unit Normalized)
            - **Index:** FAISS FlatIP (Exact Cosine)
            - **Catalog Size:** 1,069 Sarees
            - **Verified Top-1 Match:** 92.7%
            """
        )
        st.divider()
        st.caption("AI Visual Saree Search Engine • Built with Antigravity")

    # Main Header
    st.markdown('<div class="main-title">🥻 AI Saree Visual Search</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Upload any saree image to discover visually similar sarees in our catalog using multimodal AI vision embeddings.</div>',
        unsafe_allow_html=True,
    )

    # Two Column Layout
    col_input, col_results = st.columns([1, 2], gap="large")

    with col_input:
        st.subheader("1. Upload Saree Photo")
        uploaded_file = st.file_uploader(
            "Choose a saree image (JPG, PNG, WEBP):",
            type=["jpg", "jpeg", "png", "webp"],
            help="Upload a photo of a saree you like to find matching styles and fabrics.",
        )

        user_query = st.text_input(
            "Optional styling or search request:",
            value="Find sarees visually similar to this image.",
            help="Add any natural-language preferences or questions.",
        )

        if uploaded_file is not None:
            st.image(uploaded_file, caption="Uploaded Query Image", use_container_width=True)

        search_clicked = st.button("🔍 Search Similar Sarees", type="primary", use_container_width=True)

    with col_results:
        st.subheader("2. Recommended Matching Sarees")

        if search_clicked:
            if uploaded_file is None:
                st.warning("⚠️ Please upload a saree image first before searching.")
            else:
                with st.spinner("Analyzing image embeddings with SigLIP and retrieving closest matches..."):
                    try:
                        # 1. Save uploaded file to temp path
                        temp_img_path = save_uploaded_file(uploaded_file)

                        # 2. Invoke Agent
                        agent = get_agent_instance()
                        response = agent.run(
                            user_message=user_query,
                            query_image_path=str(temp_img_path),
                            top_k=top_k,
                        )

                        # 3. Render Agent Response & Product Cards
                        if response.get("success"):
                            st.success(f"✅ Found top {response['tool_output']['total_results']} visually matching sarees!")
                            
                            # Show natural language summary in an expander
                            with st.expander("📝 AI Stylist Recommendations", expanded=True):
                                st.markdown(response["response_text"])

                            # Render Product Grid
                            results = response["tool_output"].get("results", [])
                            if results:
                                # Grid layout: 2 or 3 columns per row
                                grid_cols = st.columns(2)
                                for idx, item in enumerate(results):
                                    col = grid_cols[idx % 2]
                                    with col:
                                        score = item.get("similarity_score", 0.0)
                                        score_pct = f"{score * 100:.1f}%"
                                        badge_class = "match-badge-high" if score >= 0.90 else "match-badge-mid"
                                        
                                        disc_price = item.get("Discounted Price", "-")
                                        retail_price = item.get("Retail Price", "")
                                        stock_str = item.get("Stock", "0")
                                        in_stock = stock_str.isdigit() and int(stock_str) > 0
                                        
                                        # Resolve local image path
                                        rel_path = item.get("local_image_path", "")
                                        img_file = PROJECT_ROOT / rel_path if rel_path else None
                                        
                                        # Card Header
                                        st.markdown(
                                            f"""
                                            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                                                <span class="{badge_class}">#{item.get('rank', idx + 1)} • {score_pct} Match</span>
                                                <span class="sku-pill">{item.get('SKU', '')}</span>
                                            </div>
                                            """,
                                            unsafe_allow_html=True,
                                        )

                                        # Product Image
                                        if img_file and img_file.is_file():
                                            st.image(str(img_file), use_container_width=True)
                                        elif item.get("image_url"):
                                            st.image(item["image_url"], use_container_width=True)
                                        else:
                                            st.image("https://via.placeholder.com/300x400?text=No+Image", use_container_width=True)

                                        # Product Details
                                        st.markdown(f"**{item.get('Name', 'Saree')}**")
                                        
                                        price_html = f'<span class="price-discount">₹{disc_price}</span>'
                                        if retail_price and retail_price != disc_price:
                                            price_html += f'<span class="price-retail">₹{retail_price}</span>'
                                        
                                        stock_html = f'<span class="stock-tag-in">● In Stock ({stock_str})</span>' if in_stock else '<span class="stock-tag-out">○ Out of Stock</span>'
                                        
                                        st.markdown(f"{price_html} &nbsp;|&nbsp; {stock_html}", unsafe_allow_html=True)
                                        
                                        # Website Link Button
                                        web_link = item.get("Website Link")
                                        if web_link and web_link != "#":
                                            st.link_button("🛍️ View Product on Store", web_link, use_container_width=True)
                                        
                                        st.divider()

                        else:
                            st.error(response.get("response_text", "Failed to retrieve matching sarees."))

                    except Exception as err:
                        st.error(f"⚠️ An unexpected error occurred while searching: {err}")
        else:
            st.info("👈 Upload a saree image on the left and click **Search Similar Sarees** to see visual search results.")


if __name__ == "__main__":
    main()

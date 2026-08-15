"""Evaluation script for AI Visual Saree Search Engine.

Evaluates retrieval quality across 10 diverse query sarees covering
different fabrics, colors, patterns, and saree styles.
Computes non-self nearest neighbor metrics (Top-1 and Top-5 similarities)
and saves comprehensive JSON and HTML visual evaluation reports.
"""

from __future__ import annotations

import html
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.index import load_metadata  # noqa: E402
from src.search import VisualSearchEngine  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# List of 10 diverse query definitions chosen based on metadata inspection
DIVERSE_QUERY_CONFIGS = [
    {
        "index": 0,
        "sku": "QS204820",
        "category": "Pashmina Banarasi",
        "color": "Pink",
        "pattern": "Traditional Floral Weave",
        "rationale": "Traditional heavy Banarasi silk with soft pink pastel tone and woven zari",
    },
    {
        "index": 50,
        "sku": "QS213561",
        "category": "Satin Printed",
        "color": "White & Black",
        "pattern": "Modern Monochrome Print",
        "rationale": "Modern lightweight satin saree with high-contrast graphic/monochrome print",
    },
    {
        "index": 150,
        "sku": "QS246339",
        "category": "Partywear Banarasi",
        "color": "Deep Wine",
        "pattern": "Floral Zari Border",
        "rationale": "Dark jewel tone rich wine partywear saree with floral metallic zari",
    },
    {
        "index": 250,
        "sku": "QS279512",
        "category": "Satin Banarasi",
        "color": "Royal Blue",
        "pattern": "Solid with Metallic Zari Border",
        "rationale": "Vibrant solid royal blue body with intricate gold zari border work",
    },
    {
        "index": 350,
        "sku": "QS289638",
        "category": "Mysore Silk",
        "color": "White & Olive Green",
        "pattern": "Temple & Jhumka Motif",
        "rationale": "South Indian traditional Mysore silk with temple border and jhumka motif accents",
    },
    {
        "index": 500,
        "sku": "QW207664",
        "category": "Georgette Ombre",
        "color": "Magenta & Deep Purple",
        "pattern": "Dual-Tone Gradient",
        "rationale": "Flowing lightweight georgette with vibrant magenta-to-purple gradient blend",
    },
    {
        "index": 650,
        "sku": "QS319457",
        "category": "Silk Cotton",
        "color": "Ivory & Powder Blue",
        "pattern": "Geometric Weave",
        "rationale": "Pastel summer silk cotton saree with fine geometric checks/grids",
    },
    {
        "index": 750,
        "sku": "AA207958",
        "category": "Linen Cotton",
        "color": "Multi-Color Rainbow",
        "pattern": "Multi-Color Stripes & Lace Border",
        "rationale": "Casual breathable linen cotton with vivid rainbow stripes and lace edging",
    },
    {
        "index": 900,
        "sku": "AA212503",
        "category": "Sequin Cocktail Partywear",
        "color": "Ruby Red",
        "pattern": "Full Sequin Shimmer Embroidery",
        "rationale": "High-glamour evening cocktail saree with micro-sequin reflective embroidery",
    },
    {
        "index": 1000,
        "sku": "AA311090",
        "category": "Printed Crape",
        "color": "Multicolor",
        "pattern": "Abstract Print with Mirror Work Styling",
        "rationale": "Contemporary crape with abstract multicolored strokes and designer styling",
    },
]


def select_query_items(
    metadata: list[dict[str, Any]], configs: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Resolve and validate query items from metadata against configurations."""
    selected: list[dict[str, Any]] = []
    for cfg in configs:
        target_idx = cfg["index"]
        item: dict[str, Any] | None = None
        
        # Verify index match or fallback to SKU lookup
        if 0 <= target_idx < len(metadata) and metadata[target_idx].get("SKU") == cfg["sku"]:
            item = metadata[target_idx]
        else:
            for m_item in metadata:
                if m_item.get("SKU") == cfg["sku"]:
                    item = m_item
                    break

        if item is None:
            raise ValueError(f"Could not find metadata record for SKU {cfg['sku']}")

        img_path = PROJECT_ROOT / item["local_image_path"]
        if not img_path.is_file():
            raise FileNotFoundError(f"Query image missing on disk: {img_path}")

        selected.append(
            {
                "config": cfg,
                "metadata": item,
                "local_path": img_path,
            }
        )
    return selected


def run_evaluation(
    engine: VisualSearchEngine,
    queries: list[dict[str, Any]],
    top_k_neighbors: int = 5,
) -> dict[str, Any]:
    """Execute search for each query, exclude self-match, and compute retrieval metrics."""
    logger.info("Executing evaluation on %d query images...", len(queries))
    query_evaluations: list[dict[str, Any]] = []

    img_top1_scores: list[float] = []
    img_top5_avg_scores: list[float] = []
    sku_top1_scores: list[float] = []
    sku_top5_avg_scores: list[float] = []

    print("\n" + "=" * 125)
    print("AI VISUAL SAREE SEARCH ENGINE - RETRIEVAL QUALITY EVALUATION")
    print("=" * 125)

    for q_idx, q in enumerate(queries, start=1):
        cfg = q["config"]
        meta = q["metadata"]
        img_path = q["local_path"]
        rel_img_path = meta["local_image_path"]
        norm_q_path = str(Path(rel_img_path)).replace("\\", "/")

        # Search top 20 to ensure plenty of candidates for both image-level and SKU-level filtering
        raw_results = engine.search(query_image=img_path, top_k=20)

        # Check self-retrieval (exact image path match)
        self_rank = None
        self_score = None
        for r in raw_results:
            norm_r_path = str(Path(r["local_image_path"])).replace("\\", "/")
            if norm_r_path == norm_q_path:
                self_rank = r["rank"]
                self_score = r["similarity_score"]
                break

        # 1. Image-Level Filter: Exclude the exact query image by path
        non_self_img_results = [
            r for r in raw_results
            if str(Path(r["local_image_path"])).replace("\\", "/") != norm_q_path
        ][:top_k_neighbors]

        # 2. SKU-Level Filter: Exclude all products sharing the query SKU
        non_same_sku_results = [
            r for r in raw_results
            if r["SKU"] != meta["SKU"]
        ][:top_k_neighbors]

        # Format image-level top-5 results
        formatted_neighbors: list[dict[str, Any]] = []
        for rank, r in enumerate(non_self_img_results, start=1):
            r_norm_path = str(Path(r["local_image_path"])).replace("\\", "/")
            formatted_neighbors.append(
                {
                    "rank": rank,
                    "similarity_score": round(float(r["similarity_score"]), 4),
                    "SKU": r["SKU"],
                    "Name": r["Name"],
                    "Stock": r.get("Stock", ""),
                    "Retail Price": r.get("Retail Price", ""),
                    "Discounted Price": r.get("Discounted Price", ""),
                    "image_url": r.get("image_url", ""),
                    "Website Link": r.get("Website Link", ""),
                    "local_image_path": r_norm_path,
                    "is_different_image": True,
                    "is_same_sku_variant": (r["SKU"] == meta["SKU"]),
                }
            )

        # Image-level scores
        q_img_t1 = formatted_neighbors[0]["similarity_score"] if formatted_neighbors else 0.0
        q_img_t5 = (
            sum(r["similarity_score"] for r in formatted_neighbors) / len(formatted_neighbors)
            if formatted_neighbors else 0.0
        )
        img_top1_scores.append(q_img_t1)
        img_top5_avg_scores.append(q_img_t5)

        # SKU-level scores
        q_sku_t1 = float(non_same_sku_results[0]["similarity_score"]) if non_same_sku_results else 0.0
        q_sku_t5 = (
            sum(float(r["similarity_score"]) for r in non_same_sku_results) / len(non_same_sku_results)
            if non_same_sku_results else 0.0
        )
        sku_top1_scores.append(q_sku_t1)
        sku_top5_avg_scores.append(q_sku_t5)

        # Print query and top-5 results to terminal as specified in requirements
        print(f"\nQUERY {q_idx}/{len(queries)}: [{meta.get('SKU')}] {meta.get('Name')}")
        print(f" Category: {cfg['category']} | Color: {cfg['color']} | Pattern: {cfg['pattern']}")
        print(f" Exact Query Image Path: {norm_q_path}")
        print(f" Self-Retrieval: Rank {self_rank} (Score: {self_score:.4f})" if self_rank else " Self-Retrieval: None")
        print(f" Top-1 (Different Image): {q_img_t1:.4f} | Top-5 Avg (Different Image): {q_img_t5:.4f}")
        print(f" Top-1 (Different SKU):   {q_sku_t1:.4f} | Top-5 Avg (Different SKU):   {q_sku_t5:.4f}")
        print("-" * 125)
        print(f"{'Rank':<6} {'Score':<8} {'SKU':<12} {'Price':<8} {'Result Product Name':<45} {'Result Image Filename'}")
        print("-" * 125)
        for r in formatted_neighbors:
            disc_price = r.get("Discounted Price", "-")
            img_filename = Path(r["local_image_path"]).name
            variant_marker = " (Colorway Variant)" if r["is_same_sku_variant"] else ""
            print(
                f"{r['rank']:<6} "
                f"{r['similarity_score']:<8.4f} "
                f"{r['SKU']:<12} "
                f"Rs.{disc_price:<5} "
                f"{(r['Name'][:40] + variant_marker)[:45]:<45} "
                f"{img_filename}"
            )

        query_evaluations.append(
            {
                "query_number": q_idx,
                "query_sku": meta["SKU"],
                "query_name": meta["Name"],
                "query_category": cfg["category"],
                "query_color": cfg["color"],
                "query_pattern": cfg["pattern"],
                "query_rationale": cfg["rationale"],
                "query_image_path": norm_q_path,
                "query_retail_price": meta.get("Retail Price", ""),
                "query_discounted_price": meta.get("Discounted Price", ""),
                "query_website_link": meta.get("Website Link", ""),
                "self_retrieval_rank": self_rank,
                "self_retrieval_score": round(self_score, 4) if self_score is not None else None,
                "different_image_metrics": {
                    "top1_similarity": round(q_img_t1, 4),
                    "top5_avg_similarity": round(q_img_t5, 4),
                },
                "different_sku_metrics": {
                    "top1_similarity": round(q_sku_t1, 4),
                    "top5_avg_similarity": round(q_sku_t5, 4),
                },
                "top_5_results": formatted_neighbors,
            }
        )

    # Calculate overall metrics
    avg_img_t1 = sum(img_top1_scores) / len(img_top1_scores) if img_top1_scores else 0.0
    avg_img_t5 = sum(img_top5_avg_scores) / len(img_top5_avg_scores) if img_top5_avg_scores else 0.0
    avg_sku_t1 = sum(sku_top1_scores) / len(sku_top1_scores) if sku_top1_scores else 0.0
    avg_sku_t5 = sum(sku_top5_avg_scores) / len(sku_top5_avg_scores) if sku_top5_avg_scores else 0.0

    print("\n" + "=" * 125)
    print("RETRIEVAL QUALITY SUMMARY METRICS")
    print("=" * 125)
    print(f" Total Diverse Queries Evaluated:            {len(queries)}")
    print(f" Total Indexed Dataset Products:             {engine.index.ntotal}")
    print(f" Vector Dimension:                           {engine.index.d} (SigLIP)")
    print(f" 1. DIFFERENT IMAGE (Image-Level Non-Self):")
    print(f"    - Average Top-1 Similarity:              {avg_img_t1:.4f}")
    print(f"    - Average Top-5 Similarity:              {avg_img_t5:.4f}")
    print(f"    - Top-1 Similarity Range:                {min(img_top1_scores):.4f} - {max(img_top1_scores):.4f}")
    print(f" 2. DIFFERENT SKU FAMILY (Cross-Product SKU Exclusion):")
    print(f"    - Average Top-1 Similarity:              {avg_sku_t1:.4f}")
    print(f"    - Average Top-5 Similarity:              {avg_sku_t5:.4f}")
    print(f"    - Top-1 Similarity Range:                {min(sku_top1_scores):.4f} - {max(sku_top1_scores):.4f}")
    print("=" * 125 + "\n")

    report: dict[str, Any] = {
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
        "model_name": "google/siglip-base-patch16-224",
        "embedding_dimension": int(engine.index.d),
        "total_indexed_items": int(engine.index.ntotal),
        "query_count": len(queries),
        "metrics_image_level_different_image": {
            "average_top1_similarity": round(avg_img_t1, 4),
            "average_top5_similarity": round(avg_img_t5, 4),
            "min_top1_similarity": round(min(img_top1_scores), 4),
            "max_top1_similarity": round(max(img_top1_scores), 4),
        },
        "metrics_sku_level_different_sku": {
            "average_top1_similarity": round(avg_sku_t1, 4),
            "average_top5_similarity": round(avg_sku_t5, 4),
            "min_top1_similarity": round(min(sku_top1_scores), 4),
            "max_top1_similarity": round(max(sku_top1_scores), 4),
        },
        "query_evaluations": query_evaluations,
    }
    return report


def save_json_report(report: dict[str, Any], output_path: Path) -> None:
    """Save evaluation report to JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    logger.info("Saved JSON evaluation report to: %s", output_path)


def generate_html_report(report: dict[str, Any], output_path: Path) -> None:
    """Generate a responsive, dark-mode visual HTML evaluation report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    img_metrics = report["metrics_image_level_different_image"]
    sku_metrics = report["metrics_sku_level_different_sku"]
    queries = report["query_evaluations"]

    def score_color_class(score: float) -> str:
        if score >= 0.93:
            return "badge-emerald"
        if score >= 0.88:
            return "badge-blue"
        if score >= 0.82:
            return "badge-amber"
        return "badge-purple"

    sections_html = []
    for q in queries:
        query_img_rel = "../" + q["query_image_path"].replace("\\", "/")
        q_sku = html.escape(q["query_sku"])
        q_name = html.escape(q["query_name"])
        q_cat = html.escape(q["query_category"])
        q_color = html.escape(q["query_color"])
        q_pattern = html.escape(q["query_pattern"])
        q_rationale = html.escape(q["query_rationale"])
        q_disc_price = html.escape(str(q.get("query_discounted_price", "-")))
        q_retail_price = html.escape(str(q.get("query_retail_price", "-")))
        q_img_t1 = q["different_image_metrics"]["top1_similarity"]
        q_img_t5 = q["different_image_metrics"]["top5_avg_similarity"]
        q_sku_t1 = q["different_sku_metrics"]["top1_similarity"]

        results_cards_html = []
        for r in q["top_5_results"]:
            r_img_rel = "../" + r["local_image_path"].replace("\\", "/")
            r_img_name = html.escape(Path(r["local_image_path"]).name)
            r_sku = html.escape(r["SKU"])
            r_name = html.escape(r["Name"])
            r_score = r["similarity_score"]
            r_pct = int(r_score * 100)
            r_disc = html.escape(str(r.get("Discounted Price", "-")))
            r_retail = html.escape(str(r.get("Retail Price", "-")))
            r_link = html.escape(r.get("Website Link", "#"))
            badge_cls = score_color_class(r_score)
            is_variant = r.get("is_same_sku_variant", False)

            variant_badge_html = '<span class="variant-tag">Colorway Variant</span>' if is_variant else '<span class="diff-sku-tag">Distinct SKU</span>'

            card_html = f"""
            <div class="result-card">
              <div class="result-rank-badge">#{r['rank']}</div>
              <div class="result-img-wrapper">
                <img src="{r_img_rel}" alt="{r_name}" loading="lazy" class="saree-thumbnail" />
              </div>
              <div class="result-info">
                <div class="score-row">
                  <span class="score-badge {badge_cls}">{(r_score * 100):.1f}% Match</span>
                  <span class="score-raw">Sim: {r_score:.4f}</span>
                </div>
                <div class="sim-bar-bg">
                  <div class="sim-bar-fill" style="width: {r_pct}%;"></div>
                </div>
                <div class="sku-row">
                  <span class="sku-tag">{r_sku}</span>
                  {variant_badge_html}
                </div>
                <h4 class="product-title" title="{r_name}">{r_name}</h4>
                <div class="img-filename-tag">{r_img_name}</div>
                <div class="price-row">
                  <span class="disc-price">₹{r_disc}</span>
                  {f'<span class="retail-price">₹{r_retail}</span>' if r_retail and r_retail != r_disc else ''}
                </div>
                {f'<a href="{r_link}" target="_blank" rel="noopener noreferrer" class="view-link">View Saree &rarr;</a>' if r_link != '#' else ''}
              </div>
            </div>
            """
            results_cards_html.append(card_html)

        all_results_html = "\n".join(results_cards_html)

        section_html = f"""
        <section class="query-section" id="query-{q['query_number']}">
          <div class="query-header">
            <div class="query-pill">Query {q['query_number']} of {len(queries)}</div>
            <div class="query-badges">
              <span class="tag-pill tag-cat">{q_cat}</span>
              <span class="tag-pill tag-color">{q_color}</span>
              <span class="tag-pill tag-pattern">{q_pattern}</span>
            </div>
          </div>

          <div class="query-body">
            <!-- Left: Query Card -->
            <div class="query-card">
              <div class="query-img-wrapper">
                <img src="{query_img_rel}" alt="{q_name}" class="query-image" />
                <div class="query-badge-overlay">Query Image</div>
              </div>
              <div class="query-details">
                <div class="sku-tag">{q_sku}</div>
                <h3 class="query-title">{q_name}</h3>
                <div class="img-filename-tag">{html.escape(Path(q['query_image_path']).name)}</div>
                <div class="price-row">
                  <span class="disc-price">₹{q_disc_price}</span>
                  {f'<span class="retail-price">₹{q_retail_price}</span>' if q_retail_price and q_retail_price != q_disc_price else ''}
                </div>
                <p class="query-rationale"><strong>Evaluation Intent:</strong> {q_rationale}</p>
                <div class="query-metric-box">
                  <div class="metric-mini">
                    <span class="metric-mini-label">Top-1 (Diff Image):</span>
                    <span class="metric-mini-val badge-emerald">{(q_img_t1 * 100):.1f}% ({q_img_t1:.4f})</span>
                  </div>
                  <div class="metric-mini">
                    <span class="metric-mini-label">Top-5 Avg (Diff Image):</span>
                    <span class="metric-mini-val badge-blue">{(q_img_t5 * 100):.1f}% ({q_img_t5:.4f})</span>
                  </div>
                  <div class="metric-mini">
                    <span class="metric-mini-label">Top-1 (Diff SKU):</span>
                    <span class="metric-mini-val badge-purple">{(q_sku_t1 * 100):.1f}% ({q_sku_t1:.4f})</span>
                  </div>
                </div>
              </div>
            </div>

            <!-- Right: Top 5 Results Grid -->
            <div class="results-container">
              <div class="results-heading">
                <h4>Top 5 Visual Nearest Neighbors (Different Images)</h4>
                <span class="results-sub">Ranked by SigLIP Cosine Similarity &bull; Excludes Query Image File</span>
              </div>
              <div class="results-grid">
                {all_results_html}
              </div>
            </div>
          </div>
        </section>
        """
        sections_html.append(section_html)

    all_sections_html = "\n".join(sections_html)

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AI Visual Saree Search - Retrieval Quality Evaluation</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <style>
    :root {{
      --bg-main: #090d16;
      --bg-surface: #0f172a;
      --bg-surface-elevated: #1e293b;
      --bg-card: rgba(30, 41, 59, 0.7);
      --border-subtle: rgba(255, 255, 255, 0.08);
      --border-accent: rgba(99, 102, 241, 0.3);
      --text-primary: #f8fafc;
      --text-secondary: #94a3b8;
      --text-muted: #64748b;
      --primary: #6366f1;
      --primary-hover: #4f46e5;
      --accent-emerald: #10b981;
      --accent-blue: #3b82f6;
      --accent-amber: #f59e0b;
      --accent-purple: #a855f7;
      --accent-rose: #f43f5e;
      --font-sans: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      --font-mono: 'JetBrains Mono', monospace;
    }}

    * {{
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }}

    body {{
      font-family: var(--font-sans);
      background-color: var(--bg-main);
      color: var(--text-primary);
      line-height: 1.5;
      padding: 0;
      margin: 0;
      min-height: 100vh;
      -webkit-font-smoothing: antialiased;
    }}

    /* Header */
    header {{
      background: linear-gradient(180deg, rgba(15, 23, 42, 0.95) 0%, rgba(9, 13, 22, 0.95) 100%);
      backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--border-subtle);
      position: sticky;
      top: 0;
      z-index: 100;
      padding: 1.25rem 2rem;
    }}

    .header-container {{
      max-width: 1540px;
      margin: 0 auto;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 1rem;
    }}

    .logo-area {{
      display: flex;
      align-items: center;
      gap: 0.85rem;
    }}

    .logo-icon {{
      width: 42px;
      height: 42px;
      border-radius: 12px;
      background: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
      display: flex;
      align-items: center;
      justify-content: center;
      box-shadow: 0 0 20px rgba(99, 102, 241, 0.4);
      font-size: 1.3rem;
    }}

    .title-group h1 {{
      font-size: 1.35rem;
      font-weight: 800;
      letter-spacing: -0.02em;
      background: linear-gradient(90deg, #ffffff 0%, #cbd5e1 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }}

    .title-group p {{
      font-size: 0.82rem;
      color: var(--text-secondary);
      font-weight: 500;
    }}

    .header-badges {{
      display: flex;
      gap: 0.6rem;
      align-items: center;
      flex-wrap: wrap;
    }}

    .system-badge {{
      background: rgba(255, 255, 255, 0.05);
      border: 1px solid var(--border-subtle);
      padding: 0.35rem 0.75rem;
      border-radius: 9999px;
      font-size: 0.78rem;
      font-family: var(--font-mono);
      color: var(--text-secondary);
      display: flex;
      align-items: center;
      gap: 0.4rem;
    }}

    .system-badge-pulse {{
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--accent-emerald);
      box-shadow: 0 0 8px var(--accent-emerald);
    }}

    /* Main Container */
    main {{
      max-width: 1540px;
      margin: 0 auto;
      padding: 2rem;
    }}

    /* Hero Stats */
    .hero-stats {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
      gap: 1.25rem;
      margin-bottom: 2.5rem;
    }}

    .stat-card {{
      background: var(--bg-card);
      border: 1px solid var(--border-subtle);
      border-radius: 16px;
      padding: 1.35rem 1.5rem;
      backdrop-filter: blur(12px);
      box-shadow: 0 4px 24px rgba(0, 0, 0, 0.25);
      position: relative;
      overflow: hidden;
      transition: transform 0.2s ease, border-color 0.2s ease;
    }}

    .stat-card:hover {{
      transform: translateY(-2px);
      border-color: var(--border-accent);
    }}

    .stat-card::before {{
      content: '';
      position: absolute;
      top: 0;
      left: 0;
      right: 0;
      height: 3px;
      background: linear-gradient(90deg, var(--primary), var(--accent-purple));
    }}

    .stat-card.emerald::before {{ background: linear-gradient(90deg, #10b981, #059669); }}
    .stat-card.blue::before {{ background: linear-gradient(90deg, #3b82f6, #2563eb); }}
    .stat-card.amber::before {{ background: linear-gradient(90deg, #f59e0b, #d97706); }}
    .stat-card.purple::before {{ background: linear-gradient(90deg, #8b5cf6, #7c3aed); }}

    .stat-label {{
      font-size: 0.8rem;
      color: var(--text-secondary);
      text-transform: uppercase;
      letter-spacing: 0.05em;
      font-weight: 600;
      margin-bottom: 0.4rem;
    }}

    .stat-value {{
      font-size: 2.2rem;
      font-weight: 800;
      letter-spacing: -0.02em;
      color: #ffffff;
      font-family: var(--font-sans);
    }}

    .stat-subtext {{
      font-size: 0.78rem;
      color: var(--text-muted);
      margin-top: 0.35rem;
    }}

    /* Section Cards */
    .query-section {{
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-radius: 20px;
      padding: 1.75rem;
      margin-bottom: 2.5rem;
      box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
      position: relative;
    }}

    .query-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 0.75rem;
      padding-bottom: 1.25rem;
      border-bottom: 1px solid var(--border-subtle);
      margin-bottom: 1.5rem;
    }}

    .query-pill {{
      background: linear-gradient(135deg, rgba(99, 102, 241, 0.2) 0%, rgba(168, 85, 247, 0.2) 100%);
      border: 1px solid rgba(99, 102, 241, 0.4);
      color: #c7d2fe;
      font-size: 0.82rem;
      font-weight: 700;
      padding: 0.35rem 0.9rem;
      border-radius: 9999px;
      letter-spacing: 0.02em;
    }}

    .query-badges {{
      display: flex;
      gap: 0.5rem;
      flex-wrap: wrap;
    }}

    .tag-pill {{
      padding: 0.3rem 0.75rem;
      border-radius: 8px;
      font-size: 0.75rem;
      font-weight: 600;
      border: 1px solid transparent;
    }}

    .tag-cat {{
      background: rgba(59, 130, 246, 0.12);
      color: #93c5fd;
      border-color: rgba(59, 130, 246, 0.25);
    }}

    .tag-color {{
      background: rgba(245, 158, 11, 0.12);
      color: #fcd34d;
      border-color: rgba(245, 158, 11, 0.25);
    }}

    .tag-pattern {{
      background: rgba(168, 85, 247, 0.12);
      color: #d8b4fe;
      border-color: rgba(168, 85, 247, 0.25);
    }}

    /* Query Body: Grid Layout (Query Card + 5 Result Cards) */
    .query-body {{
      display: grid;
      grid-template-columns: 310px 1fr;
      gap: 1.75rem;
    }}

    @media (max-width: 1200px) {{
      .query-body {{
        grid-template-columns: 1fr;
      }}
    }}

    /* Query Card */
    .query-card {{
      background: rgba(15, 23, 42, 0.9);
      border: 1px solid rgba(99, 102, 241, 0.35);
      border-radius: 16px;
      padding: 1.25rem;
      display: flex;
      flex-direction: column;
      gap: 1rem;
      box-shadow: 0 0 25px rgba(99, 102, 241, 0.1);
    }}

    .query-img-wrapper {{
      position: relative;
      width: 100%;
      height: 290px;
      border-radius: 12px;
      overflow: hidden;
      background: #000;
    }}

    .query-image {{
      width: 100%;
      height: 100%;
      object-fit: cover;
      transition: transform 0.3s ease;
    }}

    .query-card:hover .query-image {{
      transform: scale(1.03);
    }}

    .query-badge-overlay {{
      position: absolute;
      top: 10px;
      left: 10px;
      background: rgba(15, 23, 42, 0.85);
      backdrop-filter: blur(8px);
      border: 1px solid rgba(255, 255, 255, 0.2);
      color: #ffffff;
      font-size: 0.72rem;
      font-weight: 700;
      padding: 0.25rem 0.6rem;
      border-radius: 6px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }}

    .sku-tag {{
      font-family: var(--font-mono);
      font-size: 0.78rem;
      color: var(--primary);
      font-weight: 600;
      letter-spacing: 0.03em;
    }}

    .query-title {{
      font-size: 0.95rem;
      font-weight: 700;
      color: #ffffff;
      line-height: 1.35;
    }}

    .price-row {{
      display: flex;
      align-items: baseline;
      gap: 0.5rem;
    }}

    .disc-price {{
      font-size: 1.15rem;
      font-weight: 800;
      color: #38bdf8;
    }}

    .retail-price {{
      font-size: 0.82rem;
      color: var(--text-muted);
      text-decoration: line-through;
    }}

    .query-rationale {{
      font-size: 0.8rem;
      color: var(--text-secondary);
      line-height: 1.4;
      background: rgba(255, 255, 255, 0.03);
      padding: 0.65rem 0.75rem;
      border-radius: 8px;
      border: 1px solid var(--border-subtle);
    }}

    .query-metric-box {{
      display: flex;
      flex-direction: column;
      gap: 0.4rem;
      background: rgba(0, 0, 0, 0.2);
      padding: 0.75rem;
      border-radius: 10px;
    }}

    .metric-mini {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.78rem;
    }}

    .metric-mini-label {{
      color: var(--text-muted);
      font-weight: 500;
    }}

    /* Results Grid */
    .results-container {{
      display: flex;
      flex-direction: column;
      gap: 1rem;
    }}

    .results-heading {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      flex-wrap: wrap;
      gap: 0.5rem;
    }}

    .results-heading h4 {{
      font-size: 1.05rem;
      font-weight: 700;
      color: #e2e8f0;
    }}

    .results-sub {{
      font-size: 0.78rem;
      color: var(--text-muted);
    }}

    .results-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 1.15rem;
    }}

    /* Result Card */
    .result-card {{
      background: rgba(30, 41, 59, 0.6);
      border: 1px solid var(--border-subtle);
      border-radius: 14px;
      padding: 0.9rem;
      display: flex;
      flex-direction: column;
      gap: 0.75rem;
      position: relative;
      transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    }}

    .result-card:hover {{
      transform: translateY(-4px);
      border-color: rgba(99, 102, 241, 0.5);
      box-shadow: 0 12px 28px rgba(0, 0, 0, 0.35);
      background: rgba(30, 41, 59, 0.9);
    }}

    .result-rank-badge {{
      position: absolute;
      top: 14px;
      left: 14px;
      background: rgba(15, 23, 42, 0.85);
      backdrop-filter: blur(6px);
      border: 1px solid rgba(255, 255, 255, 0.2);
      color: #ffffff;
      font-size: 0.75rem;
      font-weight: 800;
      padding: 0.2rem 0.5rem;
      border-radius: 6px;
      z-index: 2;
    }}

    .result-img-wrapper {{
      width: 100%;
      height: 220px;
      border-radius: 10px;
      overflow: hidden;
      background: #000;
    }}

    .saree-thumbnail {{
      width: 100%;
      height: 100%;
      object-fit: cover;
      transition: transform 0.3s ease;
    }}

    .result-card:hover .saree-thumbnail {{
      transform: scale(1.05);
    }}

    .result-info {{
      display: flex;
      flex-direction: column;
      gap: 0.45rem;
      flex-grow: 1;
    }}

    .score-row {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 0.4rem;
    }}

    .score-badge {{
      padding: 0.25rem 0.55rem;
      border-radius: 6px;
      font-size: 0.72rem;
      font-weight: 700;
      font-family: var(--font-mono);
      letter-spacing: 0.02em;
    }}

    .badge-emerald {{
      background: rgba(16, 185, 129, 0.15);
      color: #34d399;
      border: 1px solid rgba(16, 185, 129, 0.3);
    }}

    .badge-blue {{
      background: rgba(59, 130, 246, 0.15);
      color: #60a5fa;
      border: 1px solid rgba(59, 130, 246, 0.3);
    }}

    .badge-amber {{
      background: rgba(245, 158, 11, 0.15);
      color: #fbbf24;
      border: 1px solid rgba(245, 158, 11, 0.3);
    }}

    .badge-purple {{
      background: rgba(168, 85, 247, 0.15);
      color: #c084fc;
      border: 1px solid rgba(168, 85, 247, 0.3);
    }}

    .score-raw {{
      font-size: 0.7rem;
      font-family: var(--font-mono);
      color: var(--text-muted);
    }}

    .sim-bar-bg {{
      width: 100%;
      height: 4px;
      background: rgba(255, 255, 255, 0.08);
      border-radius: 2px;
      overflow: hidden;
    }}

    .sim-bar-fill {{
      height: 100%;
      background: linear-gradient(90deg, #6366f1, #10b981);
      border-radius: 2px;
    }}

    .product-title {{
      font-size: 0.82rem;
      font-weight: 600;
      color: #f1f5f9;
      line-height: 1.35;
      display: -webkit-box;
      -webkit-line-clamp: 2;
      -webkit-box-orient: vertical;
      overflow: hidden;
      min-height: 2.2rem;
    }}

    .view-link {{
      font-size: 0.72rem;
      color: var(--primary);
      text-decoration: none;
      font-weight: 600;
      margin-top: auto;
      display: inline-flex;
      align-items: center;
      gap: 0.25rem;
      transition: color 0.2s ease;
    }}

    .view-link:hover {{
      color: #a5b4fc;
      text-decoration: underline;
    }}

    .sku-row {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.4rem;
      flex-wrap: wrap;
    }}

    .variant-tag {{
      background: rgba(245, 158, 11, 0.15);
      border: 1px solid rgba(245, 158, 11, 0.3);
      color: #fbbf24;
      font-size: 0.65rem;
      font-weight: 700;
      padding: 0.15rem 0.45rem;
      border-radius: 4px;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }}

    .diff-sku-tag {{
      background: rgba(99, 102, 241, 0.15);
      border: 1px solid rgba(99, 102, 241, 0.3);
      color: #a5b4fc;
      font-size: 0.65rem;
      font-weight: 700;
      padding: 0.15rem 0.45rem;
      border-radius: 4px;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }}

    .img-filename-tag {{
      font-family: var(--font-mono);
      font-size: 0.68rem;
      color: var(--text-muted);
      word-break: break-all;
      background: rgba(0, 0, 0, 0.2);
      padding: 0.2rem 0.4rem;
      border-radius: 4px;
    }}

    /* Footer */
    footer {{
      border-top: 1px solid var(--border-subtle);
      padding: 2.5rem 2rem;
      text-align: center;
      color: var(--text-muted);
      font-size: 0.82rem;
      background: var(--bg-surface);
    }}
  </style>
</head>
<body>

  <header>
    <div class="header-container">
      <div class="logo-area">
        <div class="logo-icon">✨</div>
        <div class="title-group">
          <h1>Visual Saree Retrieval Quality Report</h1>
          <p>SigLIP Vision Embeddings &bull; FAISS Exact Cosine Nearest Neighbors</p>
        </div>
      </div>
      <div class="header-badges">
        <div class="system-badge">
          <span class="system-badge-pulse"></span>
          <span>Model: SigLIP (768-D)</span>
        </div>
        <div class="system-badge">
          <span>Index: {report['total_indexed_items']} Sarees</span>
        </div>
        <div class="system-badge">
          <span>{datetime.now().strftime('%b %d, %Y')}</span>
        </div>
      </div>
    </div>
  </header>

  <main>
    <!-- KPI Hero Stats -->
    <section class="hero-stats">
      <div class="stat-card emerald">
        <div class="stat-label">Avg Top-1 (Diff Image)</div>
        <div class="stat-value">{(img_metrics['average_top1_similarity'] * 100):.1f}%</div>
        <div class="stat-subtext">Score: {img_metrics['average_top1_similarity']:.4f} (Excl. exact query image)</div>
      </div>

      <div class="stat-card blue">
        <div class="stat-label">Avg Top-5 (Diff Image)</div>
        <div class="stat-value">{(img_metrics['average_top5_similarity'] * 100):.1f}%</div>
        <div class="stat-subtext">Score: {img_metrics['average_top5_similarity']:.4f} (Excl. exact query image)</div>
      </div>

      <div class="stat-card purple">
        <div class="stat-label">Avg Top-1 (Diff SKU)</div>
        <div class="stat-value">{(sku_metrics['average_top1_similarity'] * 100):.1f}%</div>
        <div class="stat-subtext">Score: {sku_metrics['average_top1_similarity']:.4f} (Excl. entire SKU family)</div>
      </div>

      <div class="stat-card amber">
        <div class="stat-label">Evaluated Queries</div>
        <div class="stat-value">{report['query_count']}</div>
        <div class="stat-subtext">10 diverse fabrics, colors &amp; styles</div>
      </div>
    </section>

    <!-- Query Sections -->
    {all_sections_html}
  </main>

  <footer>
    <p>AI Visual Search Engine Evaluation &bull; Generated using Google SigLIP (google/siglip-base-patch16-224) &bull; FAISS FlatIP Index</p>
  </footer>

</body>
</html>
"""

    with output_path.open("w", encoding="utf-8") as f:
        f.write(html_content)
    logger.info("Saved HTML visual evaluation report to: %s", output_path)


def main() -> None:
    metadata_path = PROJECT_ROOT / "data" / "index" / "saree_metadata.json"
    index_path = PROJECT_ROOT / "data" / "index" / "saree_visual.faiss"
    json_output_path = PROJECT_ROOT / "outputs" / "retrieval_evaluation.json"
    html_output_path = PROJECT_ROOT / "outputs" / "retrieval_evaluation.html"

    logger.info("Loading metadata from: %s", metadata_path)
    metadata = load_metadata(metadata_path)

    logger.info("Selecting 10 diverse query items...")
    selected_queries = select_query_items(metadata, DIVERSE_QUERY_CONFIGS)

    logger.info("Initializing VisualSearchEngine with FAISS index at %s...", index_path)
    engine = VisualSearchEngine(index_path=index_path, metadata_path=metadata_path)

    # Run evaluation
    report = run_evaluation(engine=engine, queries=selected_queries, top_k_neighbors=5)

    # Save JSON and HTML reports
    save_json_report(report, json_output_path)
    generate_html_report(report, html_output_path)

    print(f" Evaluation successfully completed.")
    print(f" JSON results: {json_output_path}")
    print(f" HTML visual report: {html_output_path}\n")


if __name__ == "__main__":
    main()

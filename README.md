# 🥻 AI Saree Visual Search Engine

A state-of-the-art multimodal AI visual search engine and intelligent agent for Indian ethnic sarees. Upload any saree image to discover visually and stylistically matching sarees across varied weaves, fabrics, colorways, and motifs.

---

## 🌟 Architecture & Key Features

```
                         [ User / Streamlit Web UI (app.py) ]
                                          │
                                          ▼
                         [ SareeVisualAgent (src/agent.py) ]
                                          │
                                          ▼
                          [ visual_search() (src/tools.py) ]
                                          │
                                          ▼
                      [ VisualSearchEngine (src/search.py) ]
                                  │               │
                                  ▼               ▼
                      [ Google SigLIP (768-D) ]  [ FAISS FlatIP Index ]
                      (google/siglip-base)       (data/index/saree_visual.faiss)
```

1. **Vision Embeddings**: Powered by **Google SigLIP** (`google/siglip-base-patch16-224`) generating 768-dimensional, unit-normalized dense visual representations.
2. **FAISS Indexing**: Exact cosine similarity nearest-neighbor search (`IndexFlatIP`) indexing all **1,069 sarees** in the catalog.
3. **Decoupled Agent Layer**: `SareeVisualAgent` orchestrates conversational search, interprets natural-language user styling preferences, and synthesizes grounded recommendations.
4. **Zero-Hallucination Grounding**: Product titles, SKUs, pricing, match scores, and store links originate strictly from verified catalog metadata.
5. **Interactive Web App**: Responsive Streamlit application (`app.py`) featuring instant image previews, Top-K controls, and rich product cards.

---

## 📊 Verified Retrieval Quality Metrics

The visual search engine has been systematically evaluated on 10 diverse query sarees spanning various fabrics (Pashmina Banarasi, Satin, Mysore Silk, Georgette, Silk Cotton, Linen Cotton, Sequin Cocktail, Crape) and patterns:

| Metric | Score | Details |
| :--- | :---: | :--- |
| **Catalog Index Size** | **1,069** | Sarees indexed with 768-D vectors |
| **Self-Retrieval Baseline** | **100% (1.0000)** | Query image retrieved at Rank 1 |
| **Image-Level Top-1 Similarity** | **`0.9271` (92.7%)** | Average similarity of closest distinct image |
| **Image-Level Top-5 Similarity** | **`0.9048` (90.5%)** | Average similarity across top 5 results |
| **SKU-Level Top-1 Similarity** | **`0.9152` (91.5%)** | Similarity excluding entire parent SKU family |
| **SKU-Level Top-5 Similarity** | **`0.8988` (89.9%)** | Average similarity across top 5 distinct SKUs |

---

## 🚀 Setup & Installation

### 1. Prerequisites
- Python 3.10+
- Existing virtual environment: `.venv`

### 2. Install Dependencies
```bash
# Core ingestion and search dependencies
pip install -r requirements.txt

# Streamlit UI dependencies
pip install -r requirements-ui.txt
```

### 3. Optional LLM API Configuration
The agent supports Google Gemini, OpenAI, or Groq for natural-language synthesis. If no API key is provided, the agent operates in deterministic grounded mode:
```bash
# Optional: Set provider API key
export GEMINI_API_KEY="your_api_key_here"
# or
export OPENAI_API_KEY="your_api_key_here"
```

---

## 🖥️ Running the Application

### Launch Streamlit Web UI:
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### Run Automated Tests:
```bash
# 1. Test basic visual search
python scripts/test_search.py

# 2. Run retrieval quality evaluation
python scripts/evaluate_search.py

# 3. Test AI Agent Tool layer
python scripts/test_tool.py

# 4. Test LLM SareeVisualAgent
python scripts/test_agent.py

# 5. Validate Streamlit app imports
python scripts/test_app_import.py
```

---

## 📂 Project Structure

```
├── app.py                     # Streamlit web presentation layer
├── byrappa_tejas_31july.csv   # Original product dataset
├── requirements.txt           # Core search dependencies
├── requirements-ui.txt        # Streamlit presentation dependencies
├── README.md                  # Project documentation
├── data/
│   ├── images/                # 1,069 downloaded saree images (.webp)
│   ├── index/
│   │   ├── saree_visual.faiss # 1,069 FAISS 768-D vectors
│   │   └── saree_metadata.json# Aligned product metadata
│   └── temp_uploads/          # Streamlit temporary upload cache
├── outputs/
│   ├── retrieval_evaluation.json # Detailed benchmark evaluation metrics
│   └── retrieval_evaluation.html # Interactive visual evaluation dashboard
├── src/
│   ├── embeddings.py          # SigLIP image embedder utility
│   ├── index.py               # FAISS persistence & metadata management
│   ├── search.py              # VisualSearchEngine core class
│   ├── tools.py               # Agent-facing visual_search() tool
│   └── agent.py               # SareeVisualAgent natural-language layer
└── scripts/
    ├── test_search.py         # Visual search verification
    ├── evaluate_search.py     # 10-query benchmark evaluation script
    ├── test_tool.py           # Tool layer unit test
    ├── test_agent.py          # Agent layer unit test
    └── test_app_import.py     # App compilation & import verification
```

---

## 💡 How Visual Search Works

1. **Embedding**: When a user submits an image, SigLIP processes the pixel tensor through its vision transformer backbone and pools it into a 768-dimensional vector, normalized to unit Euclidean length ($\|v\|_2 = 1$).
2. **Nearest-Neighbor Retrieval**: The vector is searched against the `FAISS IndexFlatIP` index using inner product multiplication, which directly computes exact cosine similarities:
   $$\text{Similarity}(q, d) = q \cdot d = \cos(\theta)$$
3. **Agent Synthesis**: `SareeVisualAgent` receives the top-$k$ ranked matches, formats their metadata, and delivers grounded recommendations directly to the user.

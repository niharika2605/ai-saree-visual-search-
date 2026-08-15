"""AI Agent for Natural-Language Visual Saree Search.

Orchestrates user conversation and visual similarity search, ensuring
all recommendations are grounded strictly in authentic FAISS/SigLIP tool outputs.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import requests

from src.tools import visual_search

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an expert AI fashion stylist and visual saree search assistant.
Your task is to help users find sarees that match their visual preferences, color schemes, and style criteria.

CRITICAL INSTRUCTIONS:
1. Base all product recommendations and details ONLY on the provided tool output data.
2. For each recommended saree, you MUST include:
   - Full Product Name
   - SKU
   - Discounted Price (and Retail Price if available)
   - Similarity Match Score (as percentage, e.g. 94.4%)
   - Official Website Link
3. NEVER invent, hallucinate, or alter any product names, SKUs, prices, similarity scores, stock status, or URLs.
4. If a tool execution fails or an image is missing/invalid, explain the issue clearly and politely to the user.
5. Keep your tone professional, elegant, and concise. Format results in clean, readable markdown.
"""


@dataclass
class AgentResponse:
    """Structured response object returned by SareeVisualAgent."""

    response_text: str
    tool_called: str | None = None
    tool_input: dict[str, Any] | None = None
    tool_output: dict[str, Any] | None = None
    success: bool = True
    provider: str = "grounded_synthesis"

    def to_dict(self) -> dict[str, Any]:
        """Convert response to a serializable dictionary."""
        return asdict(self)


class SareeVisualAgent:
    """Natural-language agent for visual saree retrieval and styling assistance."""

    def __init__(
        self,
        api_key: str | None = None,
        provider: str | None = None,
        model_name: str | None = None,
    ) -> None:
        """Initialize the SareeVisualAgent.

        Checks environment variables for API keys if not explicitly provided:
        - GEMINI_API_KEY or GOOGLE_API_KEY
        - OPENAI_API_KEY
        - GROQ_API_KEY
        """
        self.api_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("GROQ_API_KEY")
        )

        if provider:
            self.provider = provider.lower()
        elif os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            self.provider = "gemini"
        elif os.environ.get("OPENAI_API_KEY"):
            self.provider = "openai"
        elif os.environ.get("GROQ_API_KEY"):
            self.provider = "groq"
        else:
            self.provider = "grounded_synthesis"

        if model_name:
            self.model_name = model_name
        elif self.provider == "gemini":
            self.model_name = "gemini-1.5-flash"
        elif self.provider == "openai":
            self.model_name = "gpt-4o-mini"
        elif self.provider == "groq":
            self.model_name = "llama-3.1-8b-instant"
        else:
            self.model_name = "grounded_rule_synthesis"

        logger.info(
            "SareeVisualAgent initialized (provider=%s, model=%s, has_api_key=%s)",
            self.provider,
            self.model_name,
            bool(self.api_key),
        )

    def _call_gemini_api(self, prompt: str) -> str:
        """Execute chat completion via Google Gemini REST API."""
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent?key={self.api_key}"
        headers = {"Content-Type": "application/json"}
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1024},
        }
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        data = response.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]

    def _call_openai_api(self, prompt: str) -> str:
        """Execute chat completion via OpenAI-compatible REST API."""
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
        }
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]

    def _call_groq_api(self, prompt: str) -> str:
        """Execute chat completion via Groq REST API."""
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
        }
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]

    def _synthesize_grounded_response(
        self,
        user_message: str,
        tool_results: list[dict[str, Any]],
        query_image_path: str,
    ) -> str:
        """Generate response via configured LLM provider or deterministic grounded synthesis."""
        if not tool_results:
            return "No matching sarees found in the collection. Please try another query image or adjust search filters."

        # If an LLM API key is present, use LLM for synthesis
        if self.api_key and self.provider in ("gemini", "openai", "groq"):
            prompt = f"{SYSTEM_PROMPT}\n\nUser Request: {user_message}\nQuery Image: {query_image_path}\nTool Search Results:\n{json.dumps(tool_results, indent=2)}\n\nPlease synthesize a concise, structured response recommending these matching sarees."
            try:
                if self.provider == "gemini":
                    return self._call_gemini_api(prompt)
                elif self.provider == "openai":
                    return self._call_openai_api(prompt)
                elif self.provider == "groq":
                    return self._call_groq_api(prompt)
            except Exception as err:
                logger.warning(
                    "LLM API call failed (%s). Falling back to deterministic grounded synthesis: %s",
                    self.provider,
                    err,
                )

        # Deterministic grounded synthesis (guarantees zero hallucination and 100% offline reliability)
        lines = [
            f"Here are the top {len(tool_results)} visually similar sarees matching your request:\n"
        ]
        for item in tool_results:
            rank = item.get("rank", 1)
            name = item.get("Name", "Saree")
            sku = item.get("SKU", "N/A")
            disc_price = item.get("Discounted Price", "N/A")
            retail_price = item.get("Retail Price", "")
            score = float(item.get("similarity_score", 0.0))
            score_pct = f"{score * 100:.1f}%"
            link = item.get("Website Link", "#")

            price_str = f"₹{disc_price}"
            if retail_price and retail_price != disc_price:
                price_str += f" (Retail: ₹{retail_price})"

            lines.append(f"{rank}. **{name}**")
            lines.append(f"   - **SKU**: `{sku}`")
            lines.append(f"   - **Visual Match**: `{score_pct}` (Similarity: {score:.4f})")
            lines.append(f"   - **Price**: {price_str}")
            if link and link != "#":
                lines.append(f"   - **Website Link**: [View Product on Store]({link})")
            lines.append("")

        lines.append(
            "_Recommendations retrieved using SigLIP visual embeddings & FAISS exact cosine similarity._"
        )
        return "\n".join(lines).strip()

    def run(
        self,
        user_message: str,
        query_image_path: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Process a natural language user request and optional image to return product recommendations.

        Args:
            user_message: Natural language prompt or question from the user.
            query_image_path: Optional path to a local query saree image.
            top_k: Number of visually similar sarees to retrieve (default: 5).

        Returns:
            Dictionary containing response_text, tool_called, tool_input, tool_output, and success status.
        """
        user_msg_clean = (user_message or "").strip()

        # Case 1: No image provided
        if not query_image_path or not str(query_image_path).strip():
            msg = (
                "Please provide a saree image to perform visual similarity search. "
                "You can specify a local image path (e.g. `data/images/QS204820_8fcdf868f8fba379.webp`) "
                "or upload a saree photo to find visually matching sarees in the catalog."
            )
            return AgentResponse(
                response_text=msg,
                tool_called=None,
                tool_input=None,
                tool_output=None,
                success=True,
                provider=self.provider,
            ).to_dict()

        # Case 2: Visual search request with query image
        tool_input = {"query_image_path": str(query_image_path), "top_k": top_k}
        tool_res = visual_search(query_image_path=str(query_image_path), top_k=top_k)

        # Case 3: Tool returned an error (e.g. invalid/missing image file)
        if not tool_res.get("success"):
            error_msg = tool_res.get("error", "Unknown tool error occurred.")
            response_text = f"I was unable to search for matching sarees because the query image could not be processed:\n\n> ⚠️ **Error:** {error_msg}\n\nPlease check the image path and try again."
            return AgentResponse(
                response_text=response_text,
                tool_called="visual_search",
                tool_input=tool_input,
                tool_output=tool_res,
                success=False,
                provider=self.provider,
            ).to_dict()

        # Case 4: Tool succeeded with results
        results = tool_res.get("results", [])
        response_text = self._synthesize_grounded_response(
            user_message=user_msg_clean,
            tool_results=results,
            query_image_path=str(query_image_path),
        )

        return AgentResponse(
            response_text=response_text,
            tool_called="visual_search",
            tool_input=tool_input,
            tool_output=tool_res,
            success=True,
            provider=self.provider,
        ).to_dict()

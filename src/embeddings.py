"""CPU-friendly SigLIP image embedding utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image, ImageFile
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

# Allows PIL to load images which are missing a final few bytes. Corrupt images
# still raise an exception and are recorded by the calling pipeline.
ImageFile.LOAD_TRUNCATED_IMAGES = True

DEFAULT_MODEL_NAME = "google/siglip-base-patch16-224"


class SigLIPEmbedder:
    """Generate L2-normalized image embeddings with a pretrained SigLIP model."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, device: str | None = None) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @staticmethod
    def _load_rgb_image(path: Path) -> Image.Image:
        # copy() detaches the result from the file handle before batching.
        with Image.open(path) as image:
            return image.convert("RGB").copy()

    @staticmethod
    def _feature_tensor(model_output: object) -> torch.Tensor:
        """Extract the pooled image vector returned by the installed SigLIP API.

        Transformers versions differ here: some return a tensor from
        ``get_image_features`` while newer versions return
        ``BaseModelOutputWithPooling``.  The latter's documented image feature
        is ``pooler_output`` (not an arbitrary token-level hidden state).
        """
        if isinstance(model_output, torch.Tensor):
            features = model_output
        else:
            features = getattr(model_output, "pooler_output", None)

        if not isinstance(features, torch.Tensor) or features.ndim != 2:
            shape = getattr(features, "shape", None)
            raise RuntimeError(
                "SigLIP get_image_features() did not return a 2D pooled image tensor. "
                f"Got {type(model_output).__name__} with pooler_output shape {shape}."
            )
        return features

    def embed_paths(self, image_paths: Iterable[Path], batch_size: int = 16) -> np.ndarray:
        """Embed paths in batches and return float32 vectors normalized to unit length."""
        paths = list(image_paths)
        if not paths:
            raise ValueError("At least one image is required to generate embeddings.")

        batches: list[np.ndarray] = []
        for start in tqdm(
            range(0, len(paths), batch_size),
            desc="Embedding images",
            unit="batch",
        ):
            images = [self._load_rgb_image(path) for path in paths[start : start + batch_size]]
            inputs = self.processor(images=images, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(self.device)
            with torch.inference_mode():
                model_output = self.model.get_image_features(pixel_values=pixel_values)
                features = self._feature_tensor(model_output)
                features = torch.nn.functional.normalize(features, p=2, dim=1)
            batches.append(features.cpu().numpy().astype(np.float32, copy=False))

        return np.vstack(batches)

    def embed_image(self, image: Image.Image | Path | str) -> np.ndarray:
        """Embed a single PIL Image or file path and return a 2D float32 normalized vector."""
        if isinstance(image, (str, Path)):
            img_path = Path(image)
            if not img_path.is_file():
                raise FileNotFoundError(f"Image file not found: {img_path}")
            pil_img = self._load_rgb_image(img_path)
        elif isinstance(image, Image.Image):
            pil_img = image.convert("RGB")
        else:
            raise TypeError(f"Expected PIL Image, Path, or str; got {type(image).__name__}")

        inputs = self.processor(images=[pil_img], return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        with torch.inference_mode():
            model_output = self.model.get_image_features(pixel_values=pixel_values)
            features = self._feature_tensor(model_output)
            features = torch.nn.functional.normalize(features, p=2, dim=1)
        return features.cpu().numpy().astype(np.float32, copy=False)


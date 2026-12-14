"""
LYNX classifier model.

Architecture confirmed from checkpoint lynx_transformer.pth:
  classifier.0  Linear(768, 256)
  classifier.1  GELU  (no params — consistent with encoder hidden_act=gelu)
  classifier.2  LayerNorm(256)
  classifier.3  Dropout  (no params)
  classifier.4  Linear(256, 128)
  classifier.5  GELU  (no params)
  classifier.6  LayerNorm(128)
  classifier.7  Dropout  (no params)
  classifier.8  Linear(128, 2)

Pooling: attention-mask-weighted mean of all token embeddings (mean pooling).
Evidence: CLS-token pooling produces ~90-95% P(BIG) for ALL inputs regardless
of complexity, indicating a training/inference mismatch. Mean pooling produces
meaningful discrimination (simple questions ~2-5% P(BIG), complex ~50-99%)
consistent with a model trained to distinguish question complexity.
The encoder is stored as float16; the CLS/mean representation is cast to
float32 before the classifier head, which holds float32 weights.
"""

import json
import logging
from pathlib import Path
from typing import Union

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

logger = logging.getLogger(__name__)

_BASE = Path(__file__).resolve().parent.parent


class LYNXClassifier(nn.Module):
    def __init__(self, encoder: nn.Module, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Sequential(
            nn.Linear(768, 256),   # 0
            nn.GELU(),             # 1
            nn.LayerNorm(256),     # 2
            nn.Dropout(dropout),   # 3
            nn.Linear(256, 128),   # 4
            nn.GELU(),             # 5
            nn.LayerNorm(128),     # 6
            nn.Dropout(dropout),   # 7
            nn.Linear(128, 2),     # 8
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Mean pooling: attention-mask-weighted average over all token positions.
        # Cast to float32: encoder is stored as float16, classifier weights are float32.
        last_hidden = outputs.last_hidden_state  # [B, T, 768] float16
        mask = attention_mask.unsqueeze(-1).float()  # [B, T, 1]
        mean_repr = (last_hidden.float() * mask).sum(dim=1) / mask.sum(dim=1)  # [B, 768]
        return self.classifier(mean_repr)


class LYNX:
    """Loads the trained LYNX checkpoint and runs inference."""

    def __init__(self, device: str | None = None) -> None:
        with open(_BASE / "config.json", encoding="utf-8") as fh:
            self.config = json.load(fh)

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(_BASE / "tokenizer"), local_files_only=True
        )
        encoder = AutoModel.from_pretrained(
            str(_BASE / "encoder"), local_files_only=True
        )
        self.model = LYNXClassifier(encoder)

        checkpoint = torch.load(
            _BASE / "lynx_transformer.pth",
            map_location="cpu",
            weights_only=True,
        )
        self.model.load_state_dict(checkpoint)
        self.model.to(self.device)
        self.model.eval()
        logger.info("LYNX loaded on %s", self.device)

    def predict(self, question: Union[str, list[str]]) -> Union[dict, list[dict]]:
        """
        Classify one question or a batch.

        Returns a dict for a single string, or a list of dicts for a list.
        Each dict contains: question, prediction, small_probability, big_probability.
        """
        single = isinstance(question, str)
        questions = [question] if single else question

        if not questions:
            return [] if not single else self._empty_result("")

        inputs = self.tokenizer(
            questions,
            return_tensors="pt",
            truncation=True,
            max_length=self.config["max_length"],
            padding="max_length",
        )
        inputs = {
            k: v.to(self.device)
            for k, v in inputs.items()
            if k in ("input_ids", "attention_mask")
        }

        with torch.inference_mode():
            logits = self.model(**inputs)
            probs = torch.softmax(logits, dim=-1)

        results = [
            {
                "question": q,
                "prediction": "BIG" if probs[i][1].item() >= probs[i][0].item() else "SMALL",
                "small_probability": probs[i][0].item(),
                "big_probability": probs[i][1].item(),
            }
            for i, q in enumerate(questions)
        ]
        return results[0] if single else results

    @staticmethod
    def _empty_result(question: str) -> dict:
        return {
            "question": question,
            "prediction": None,
            "small_probability": None,
            "big_probability": None,
        }

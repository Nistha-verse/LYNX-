"""
LYNX routing engine.

Translates classifier probabilities into a model selection decision.
Threshold is read from config.json (key: "threshold").

Decision logic:
  big_probability >= threshold  →  BIG  (large model)
  big_probability <  threshold  →  SMALL (small model)

The threshold guards against uncertain predictions drifting toward BIG.
A low threshold (default 0.25) means the router escalates to BIG only
when the classifier is reasonably confident.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_BASE = Path(__file__).resolve().parent.parent


@dataclass
class RoutingDecision:
    selected_model: str       # model identifier from config
    model_size: str           # "SMALL" or "BIG"
    reason: str               # human-readable explanation
    small_probability: float
    big_probability: float
    threshold: float


class LYNXRouter:
    """Maps LYNX classifier output to a concrete model selection."""

    def __init__(self, config: dict | None = None) -> None:
        if config is None:
            with open(_BASE / "config.json", encoding="utf-8") as fh:
                config = json.load(fh)
        self.threshold: float = float(config["threshold"])
        self.small_model: str = config["small_model"]
        self.big_model: str = config["big_model"]

    def route(
        self,
        small_probability: float,
        big_probability: float,
    ) -> RoutingDecision:
        """
        Decide which model to use given classifier probabilities.

        Args:
            small_probability: P(SMALL) from LYNX classifier.
            big_probability:   P(BIG)   from LYNX classifier.

        Returns:
            RoutingDecision with selected model and reason.
        """
        if big_probability >= self.threshold:
            return RoutingDecision(
                selected_model=self.big_model,
                model_size="BIG",
                reason=(
                    f"big_probability {big_probability:.4f} >= "
                    f"threshold {self.threshold}"
                ),
                small_probability=small_probability,
                big_probability=big_probability,
                threshold=self.threshold,
            )
        return RoutingDecision(
            selected_model=self.small_model,
            model_size="SMALL",
            reason=(
                f"big_probability {big_probability:.4f} < "
                f"threshold {self.threshold}"
            ),
            small_probability=small_probability,
            big_probability=big_probability,
            threshold=self.threshold,
        )

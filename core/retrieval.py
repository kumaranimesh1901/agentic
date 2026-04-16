"""
Product Retrieval Agent — Loads the product catalogue and filters it
based on structured intent parameters (category, budget, key_features).
"""

import os
import pandas as pd

# Resolve the CSV path relative to the project root (works from any cwd)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_DATA_PATH = os.path.join(_PROJECT_ROOT, "data", "products.csv")


class RetrievalAgent:
    """Filters the product catalogue by category and budget constraints."""

    def __init__(self, data_path: str = _DEFAULT_DATA_PATH):
        self.df = pd.read_csv(data_path)

    def retrieve(self, intent: dict) -> pd.DataFrame:
        """Return a filtered DataFrame of products matching *intent*."""
        filtered = self.df.copy()

        # ── Category filter ───────────────────────────────────────
        # The IntentAgent already canonicalises the category to one of:
        # phone | laptop | tablet | smartwatch | headphone (or None).
        # We do a strict equality check — no fallback to name search,
        # which would produce wrong-category results.
        category = (intent.get("category") or "").lower().strip()
        if category:
            filtered = filtered[filtered["category"].str.lower() == category]

        # ── Brand filter ──────────────────────────────────────────
        # If user mentioned a specific brand (e.g. "samsung phone"), filter to it.
        # Soft filter: if no matches, keep everything (don't return empty).
        brands = intent.get("preferred_brands") or []
        if brands:
            brand_mask = filtered["brand"].str.lower().apply(
                lambda b: any(br.lower() in b for br in brands)
            )
            if brand_mask.any():
                filtered = filtered[brand_mask]

        # ── Budget filter ─────────────────────────────────────────
        budget = intent.get("budget")
        if budget is not None:
            try:
                filtered = filtered[filtered["price"] <= int(budget)]
            except (ValueError, TypeError):
                pass

        # ── Feature-aware ranking ────────────────────────────────
        # Sort products whose specs match the user's desired features higher.
        features = intent.get("key_features") or []
        if features and not filtered.empty:
            def _feature_score(specs: str) -> int:
                specs_lower = str(specs).lower()
                return sum(1 for f in features if f.lower() in specs_lower)

            filtered = filtered.copy()
            filtered["_score"] = filtered["specs"].apply(_feature_score)
            filtered = filtered.sort_values(
                by=["_score", "rating"], ascending=[False, False]
            ).drop(columns=["_score"])
        else:
            # Default sort: highest rating first
            filtered = filtered.sort_values(by="rating", ascending=False)

        return filtered.head(10).reset_index(drop=True)

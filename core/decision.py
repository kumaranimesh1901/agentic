"""
Multi-Agent Decision System — Three expert agents that each evaluate
the filtered product list from a different perspective:
  - BudgetAgent  -> cheapest option
  - QualityAgent -> highest-rated / best-spec option
  - BrandAgent   -> trusted or user-preferred brand
"""
from __future__ import annotations

import pandas as pd
from typing import Optional


def _safe_int(val):
    """Convert numpy int64 / float to native Python int for JSON safety."""
    try:
        return int(val)
    except (ValueError, TypeError):
        return val


class BudgetAgent:
    """Prioritises the lowest-priced product."""

    def evaluate(self, products: pd.DataFrame) -> Optional[dict]:
        if products.empty:
            return None
        best = products.sort_values(by="price", ascending=True).iloc[0]
        return {
            "agent": "💰 Budget Agent",
            "product_id": _safe_int(best["id"]),
            "product_name": str(best["name"]),
            "reasoning": f"Most affordable option at ₹{int(best['price']):,}.",
        }


class QualityAgent:
    """Prioritises the highest rating and best specifications."""

    def evaluate(self, products: pd.DataFrame, intent: dict) -> Optional[dict]:
        if products.empty:
            return None

        # Sort by rating (desc), break ties by price (lower is better)
        best = products.sort_values(
            by=["rating", "price"], ascending=[False, True]
        ).iloc[0]
        return {
            "agent": "⭐ Quality Agent",
            "product_id": _safe_int(best["id"]),
            "product_name": str(best["name"]),
            "reasoning": (
                f"Highest quality rating ({best['rating']}⭐) with excellent "
                f"specs: {best['specs']}."
            ),
        }


class BrandAgent:
    """Prioritises brands the user has historically preferred (via Memory Agent).
    Falls back to the highest-rated product if no brand preference is known."""

    def evaluate(self, products: pd.DataFrame, memory_prefs: dict) -> Optional[dict]:
        if products.empty:
            return None

        preferred_brands = memory_prefs.get("preferred_brands", [])

        if preferred_brands:
            for brand in preferred_brands:
                matches = products[
                    products["brand"].str.contains(brand, case=False, na=False)
                ]
                if not matches.empty:
                    best = matches.sort_values(by="rating", ascending=False).iloc[0]
                    return {
                        "agent": "🏷️ Brand Agent",
                        "product_id": _safe_int(best["id"]),
                        "product_name": str(best["name"]),
                        "reasoning": (
                            f"Matches preferred brand '{best['brand']}' "
                            f"with a {best['rating']}⭐ rating."
                        ),
                    }

        # Fallback: pick the highest-rated product (brand trust ~ reputation)
        best = products.sort_values(by="rating", ascending=False).iloc[0]
        return {
            "agent": "🏷️ Brand Agent",
            "product_id": _safe_int(best["id"]),
            "product_name": str(best["name"]),
            "reasoning": f"Selected reputable brand {best['brand']} ({best['rating']}⭐).",
        }

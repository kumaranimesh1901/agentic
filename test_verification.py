"""
Quick verification script — tests all non-LLM agents end-to-end.
Run:  python test_verification.py
"""

import os
import sys

# Ensure imports resolve from project root
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

from core.memory import MemoryAgent
from core.retrieval import RetrievalAgent
from core.decision import BudgetAgent, QualityAgent, BrandAgent


def main():
    print("=" * 50)
    print("  Multi-Agent E-Commerce — Verification Suite")
    print("=" * 50)

    # ── 1. Memory Agent ──────────────────────────────────────────
    print("\n[1/4] Testing Memory Agent…")
    mem = MemoryAgent()
    mem.update_preferences("test_user", preferred_brands=["Apple", "Samsung"])
    prefs = mem.get_preferences("test_user")
    assert "Apple" in prefs.get("preferred_brands", []), "Memory read/write failed"
    print(f"  ✅ Stored & retrieved preferences: {prefs}")

    # ── 2. Retrieval Agent ───────────────────────────────────────
    print("\n[2/4] Testing Retrieval Agent…")
    ret = RetrievalAgent()
    intent = {"category": "phone", "budget": 60000, "key_features": ["gaming"]}
    products = ret.retrieve(intent)
    assert not products.empty, "Retrieval returned no products"
    print(f"  ✅ Retrieved {len(products)} phones under ₹60,000")
    print(f"     Top result: {products.iloc[0]['name']}")

    # ── 3. Decision Agents ───────────────────────────────────────
    print("\n[3/4] Testing Decision Agents…")

    budget_rec = BudgetAgent().evaluate(products)
    assert budget_rec is not None, "BudgetAgent returned None"
    assert isinstance(budget_rec["product_id"], int), \
        f"product_id is {type(budget_rec['product_id'])}, expected int"
    print(f"  ✅ Budget Agent  → {budget_rec['product_name']}: {budget_rec['reasoning']}")

    quality_rec = QualityAgent().evaluate(products, intent)
    assert quality_rec is not None, "QualityAgent returned None"
    print(f"  ✅ Quality Agent → {quality_rec['product_name']}: {quality_rec['reasoning']}")

    brand_rec = BrandAgent().evaluate(products, prefs)
    assert brand_rec is not None, "BrandAgent returned None"
    print(f"  ✅ Brand Agent   → {brand_rec['product_name']}: {brand_rec['reasoning']}")

    # ── 4. Edge-case: empty products ─────────────────────────────
    print("\n[4/4] Testing edge cases…")
    import pandas as pd
    empty_df = pd.DataFrame()
    assert BudgetAgent().evaluate(empty_df) is None, "Should return None for empty df"
    assert QualityAgent().evaluate(empty_df, {}) is None, "Should return None for empty df"
    assert BrandAgent().evaluate(empty_df, {}) is None, "Should return None for empty df"
    print("  ✅ All agents handle empty product lists gracefully")

    print("\n" + "=" * 50)
    print("  ALL TESTS PASSED ✅")
    print("=" * 50)


if __name__ == "__main__":
    main()

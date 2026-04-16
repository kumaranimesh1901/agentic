"""
Intent Understanding Agent — Extracts structured search parameters from free-form input.
Uses direct JSON prompt (no structured_output wrapper) for Python 3.9 compatibility.
"""

import json
import re
from typing import Optional, List
from pydantic import BaseModel, Field


class IntentOutput(BaseModel):
    category: Optional[str] = Field(default=None)
    budget: Optional[int] = Field(default=None)
    preferred_brands: Optional[List[str]] = Field(default=None)
    key_features: Optional[List[str]] = Field(default=None)


class IntentAgent:
    """Parses natural-language queries into structured JSON using a direct prompt."""

    VALID_CATEGORIES = {"phone", "laptop", "tablet", "smartwatch", "headphone"}
    CATEGORY_SYNONYMS = {
        "mobile": "phone", "cell": "phone", "smartphone": "phone",
        "computer": "laptop", "pc": "laptop", "notebook": "laptop", "macbook": "laptop",
        "ipad": "tablet", "tab": "tablet",
        "watch": "smartwatch",
        # headphone synonyms listed BEFORE 'phone' to avoid 'headphones' matching 'phone'
        "headphones": "headphone", "earphones": "headphone", "earbuds": "headphone",
        "earphone": "headphone", "airpods": "headphone", "buds": "headphone",
    }

    def __init__(self, llm):
        # Use raw LLM — NOT with_structured_output — for compatibility on Python 3.9
        self.llm = llm

    def process(self, query: str) -> dict:
        """Parse *query* and return a dict with category/budget/brands/features."""

        # ── Fast path: run keyword fallback first (microseconds, no API cost)
        raw_intent = self._fallback_parse(query)

        # If fallback confidently found a category, skip the LLM entirely.
        # Covers the vast majority of real queries: 'samsung phone', 'gaming laptop under 80k', etc.
        if raw_intent["category"] is not None:
            return raw_intent

        # ── Slow path: LLM only for truly ambiguous queries (no recognisable category)
        if self.llm is None:
            return raw_intent

        prompt = (
            "You are an e-commerce search intent extractor. Be strict and literal.\n"
            f"Query: \"{query}\"\n\n"
            "Return ONLY valid JSON with these exact keys:\n"
            "  category  -> ONLY one of: phone, laptop, tablet, smartwatch, headphone (or null)\n"
            "  budget    -> max price as integer in INR (null if not mentioned)\n"
            "  preferred_brands -> brands EXPLICITLY mentioned by the user ([] if none)\n"
            "  key_features -> features explicitly requested like gaming, camera ([] if none)\n"
            "Return ONLY the JSON. No markdown, no explanation."
        )
        try:
            result = self.llm.invoke(prompt)
            content = re.sub(r"```json|```", "", result.content).strip()
            data = json.loads(content)
            data["preferred_brands"] = data.get("preferred_brands") or []
            data["key_features"] = data.get("key_features") or []
            cat = (data.get("category") or "").lower().strip()
            data["category"] = self.CATEGORY_SYNONYMS.get(cat, cat) or None
            return data
        except Exception as e:
            print(f"[IntentAgent] LLM parse failed: {e}. Using keyword fallback.")
            return raw_intent

    def _fallback_parse(self, query: str) -> dict:
        """
        Pure keyword-based fallback (no LLM). Always fast, never fails.
        Used when LLM call errors out or returns bad JSON.
        """
        q = query.lower()

        # Category detection — check longer synonyms first via CATEGORY_SYNONYMS dict,
        # then fall back to exact word-boundary match for canonical category names.
        category = None
        for keyword, cat in self.CATEGORY_SYNONYMS.items():
            if re.search(r'\b' + re.escape(keyword) + r'\b', q):
                category = cat
                break
        if category is None:
            for cat in self.VALID_CATEGORIES:
                if re.search(r'\b' + re.escape(cat) + r'\b', q):
                    category = cat
                    break

        # Budget detection: find patterns like "under 30000", "below 30k", "30,000", "₹30000"
        budget = None
        budget_patterns = [
            r"(?:under|below|less than|upto|up to|within|budget of)[\s₹]*([0-9,]+)\s*k?\b",
            r"₹\s*([0-9,]+)\s*k?\b",
            r"\b([0-9,]+)\s*k\b",
        ]
        for pattern in budget_patterns:
            m = re.search(pattern, q)
            if m:
                raw = m.group(1).replace(",", "")
                budget = int(raw) * 1000 if "k" in m.group(0).lower().split(raw)[-1] else int(raw)
                break

        # Brand detection
        known_brands = [
            "apple", "samsung", "oneplus", "xiaomi", "redmi", "poco",
            "google", "nothing", "motorola", "sony", "dell", "hp", "lenovo",
            "asus", "acer", "bose", "garmin", "oppo", "vivo", "realme",
        ]
        preferred_brands = [b.capitalize() for b in known_brands if b in q]

        # Feature detection
        feature_keywords = [
            "gaming", "camera", "battery", "fast charging", "5g",
            "video editing", "slim", "lightweight", "amoled", "oled",
            "noise cancelling", "waterproof", "student", "office",
        ]
        key_features = [f for f in feature_keywords if f in q]

        return {
            "category": category,
            "budget": budget,
            "preferred_brands": preferred_brands,
            "key_features": key_features,
        }

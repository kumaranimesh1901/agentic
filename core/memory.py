"""
Memory Agent — Persists user preferences (preferred brands, budget ranges)
across sessions using a simple JSON-backed store.
"""

import json
import os

# Resolve the memory file path relative to the project root,
# not the process working directory — avoids FileNotFoundError
# when Streamlit is launched from a different folder.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEMORY_FILE = os.path.join(_PROJECT_ROOT, "data", "memory.json")


class MemoryAgent:
    """Stores and retrieves per-user preferences to personalize recommendations."""

    def __init__(self):
        # Ensure the data directory and memory file exist on first run
        os.makedirs(os.path.dirname(MEMORY_FILE), exist_ok=True)
        if not os.path.exists(MEMORY_FILE):
            with open(MEMORY_FILE, "w") as f:
                json.dump({}, f)

    # ── Read ──────────────────────────────────────────────────────
    def get_preferences(self, user_id: str) -> dict:
        """Return the stored preference dict for *user_id*, or {} if none."""
        try:
            with open(MEMORY_FILE, "r") as f:
                data = json.load(f)
            return data.get(user_id, {})
        except (json.JSONDecodeError, FileNotFoundError):
            return {}

    # ── Write ─────────────────────────────────────────────────────
    def update_preferences(self, user_id: str, preferred_brands: list = None,
                           budget_range: int = None):
        """
        Selectively update only meaningful preference keys.
        We intentionally do NOT dump the full intent dict here — that would
        pollute memory with transient query parameters like 'category'.
        """
        try:
            with open(MEMORY_FILE, "r") as f:
                data = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            data = {}

        if user_id not in data:
            data[user_id] = {}

        # Merge preferred brands (keep unique, case-preserved)
        if preferred_brands:
            existing = data[user_id].get("preferred_brands", [])
            merged = list({b.strip(): b.strip() for b in existing + preferred_brands}.values())
            data[user_id]["preferred_brands"] = merged

        # Track most recent budget as a hint for future sessions
        if budget_range is not None:
            data[user_id]["last_budget"] = budget_range

        with open(MEMORY_FILE, "w") as f:
            json.dump(data, f, indent=4)

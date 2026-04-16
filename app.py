"""
Multi-Agent Intelligent E-Commerce Assistant — Streamlit UI

Orchestrates the full agent pipeline:
  Memory → Intent → Retrieval → Budget/Quality/Brand → Final Decision → Explanation
"""

import os
import sys
import streamlit as st
import pandas as pd
from langchain_google_genai import ChatGoogleGenerativeAI

# ── Ensure imports work regardless of the working directory ──────────
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from core.memory import MemoryAgent
from core.intent import IntentAgent
from core.retrieval import RetrievalAgent
from core.decision import BudgetAgent, QualityAgent, BrandAgent
from core.orchestrator import FinalDecisionAgent, ExplainabilityAgent

# ── Page config ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="Multi-Agent E-Commerce Assistant",
    page_icon="🛒",
    layout="wide",
)

st.title("Multi-Agent Intelligent E-Commerce Assistant 🛒")

st.markdown("""
This application demonstrates a **Multi-Agent System** where different AI agents collaborate:
- **🧠 Memory Agent** — Remembers your preferred brands across sessions.
- **🕵️ Intent Agent** — Understands your natural-language query.
- **📦 Retrieval Agent** — Searches the product catalogue.
- **💰⭐🏷️ Budget / Quality / Brand Agents** — Make expert recommendations.
- **✅ Final Decision Agent** — Aggregates recommendations for the best pick.
- **✨ Explainability Agent** — Tells you *why* it was picked.
""")

# ── Sidebar ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Google AI Studio API Key", type="password")
    user_id = st.text_input("Username (for Memory Agent)", value="guest")
    st.divider()
    st.caption("Powered by Google Gemini + LangChain")

if not api_key:
    st.info("👈 Enter your Google API Key in the sidebar to get started.")
    st.stop()

# ── Initialise LLM & agents (cached so they don't rebuild on every rerun) ──
@st.cache_resource
def get_llm(key: str):
    return ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=key,
        temperature=0.2,
    )

try:
    llm = get_llm(api_key)
except Exception as e:
    st.error(f"Error initialising LLM: {e}")
    st.stop()

memory_agent = MemoryAgent()
intent_agent = IntentAgent(llm)
retrieval_agent = RetrievalAgent()          # uses absolute path internally
budget_agent = BudgetAgent()
quality_agent = QualityAgent()
brand_agent = BrandAgent()
final_agent = FinalDecisionAgent()          # no LLM needed — uses weighted voting
explain_agent = ExplainabilityAgent(llm)

# ── User input ───────────────────────────────────────────────────────
query = st.text_input(
    "🔍 What are you looking for today?",
    placeholder="e.g., I want a gaming phone under 30000",
)

if st.button("Search", type="primary") and query:
    with st.spinner("Agents are collaborating to find the best product…"):

        # ─────────────────────────────────────────────────────────
        # Step 1 — Memory Agent: load past preferences
        # ─────────────────────────────────────────────────────────
        past_prefs = memory_agent.get_preferences(user_id)

        # ─────────────────────────────────────────────────────────
        # Step 2 — Intent Understanding Agent
        # ─────────────────────────────────────────────────────────
        intent = intent_agent.process(query)

        st.subheader("🕵️ Step 1 · Intent Understanding Agent")
        st.json(intent)

        # Merge remembered brands into the current intent
        remembered_brands = past_prefs.get("preferred_brands", [])
        if remembered_brands:
            st.info(
                f"**🧠 Memory Agent:** Found past preferred brands for "
                f"**{user_id}**: {', '.join(remembered_brands)}"
            )
            current_brands = intent.get("preferred_brands") or []
            intent["preferred_brands"] = list(
                set(current_brands + remembered_brands)
            )
        else:
            st.info(
                f"**🧠 Memory Agent:** No past preferences found for **{user_id}**."
            )

        # Persist any new brands the user mentioned
        new_brands = intent.get("preferred_brands") or []
        if new_brands:
            memory_agent.update_preferences(
                user_id,
                preferred_brands=new_brands,
                budget_range=intent.get("budget"),
            )

        # ─────────────────────────────────────────────────────────
        # Step 3 — Product Retrieval Agent
        # ─────────────────────────────────────────────────────────
        products = retrieval_agent.retrieve(intent)

        st.subheader("📦 Step 2 · Product Retrieval Agent")
        if products.empty:
            st.error(
                "No products found matching your criteria. "
                "Try a higher budget or broader category."
            )
            st.stop()

        st.write(f"Found **{len(products)}** products matching your intent:")
        st.dataframe(
            products[["name", "brand", "price", "rating", "specs"]],
            use_container_width=True,
            hide_index=True,
        )

        # ─────────────────────────────────────────────────────────
        # Step 4 — Multi-Agent Decision System (parallel evaluation)
        # ─────────────────────────────────────────────────────────
        st.subheader("🧠 Step 3 · Multi-Agent Decision System")

        budget_rec = budget_agent.evaluate(products)
        quality_rec = quality_agent.evaluate(products, intent)
        brand_rec = brand_agent.evaluate(products, past_prefs)

        expert_outputs = [r for r in [budget_rec, quality_rec, brand_rec] if r]

        # Safely render columns — only as many as we have results
        if expert_outputs:
            cols = st.columns(len(expert_outputs))
            for i, rec in enumerate(expert_outputs):
                with cols[i]:
                    st.success(f"**{rec['agent']}**")
                    st.write(f"**Chose:** {rec['product_name']}")
                    st.caption(rec["reasoning"])
        else:
            st.warning("Expert agents could not produce recommendations.")
            st.stop()

        # ─────────────────────────────────────────────────────────
        # Step 5 — Final Decision Agent
        # ─────────────────────────────────────────────────────────
        final_product = final_agent.process(expert_outputs, products)

        # ─────────────────────────────────────────────────────────
        # Step 6 — Explainability Agent
        # ─────────────────────────────────────────────────────────
        explanation = explain_agent.generate_explanation(
            final_product, intent, expert_outputs
        )

        st.subheader("✅ Step 4 · Final Recommendation")
        col_left, col_right = st.columns([1, 2])
        with col_left:
            st.metric(
                label=final_product["name"],
                value=f"₹{int(final_product['price']):,}",
            )
            st.caption(
                f"Brand: {final_product['brand']}  ·  "
                f"Rating: {final_product['rating']}⭐"
            )
            st.info(f"**Specs:** {final_product['specs']}")
        with col_right:
            st.markdown("### ✨ Why this product?")
            st.write(explanation)

        # ─────────────────────────────────────────────────────────
        # Agent interaction log (for demo / documentation)
        # ─────────────────────────────────────────────────────────
        with st.expander("📋 Agent Interaction Log"):
            st.write("**1. Memory Agent** → Loaded preferences:", past_prefs or "None")
            st.write("**2. Intent Agent** → Extracted:", intent)
            st.write(f"**3. Retrieval Agent** → Returned {len(products)} products")
            for rec in expert_outputs:
                st.write(f"**4. {rec['agent']}** → {rec['product_name']}: {rec['reasoning']}")
            st.write(
                f"**5. Final Decision Agent** → Selected: "
                f"{final_product['name']} (ID {final_product['id']})"
            )
            st.write(f"**6. Explainability Agent** → {explanation}")

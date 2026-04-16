# Multi-Agent Intelligent E-Commerce Assistant

A complete end-to-end AI-powered web application that uses multiple collaborating agents to help users choose the best product based on intent, budget, and preferences.

## Architecture
The system employs the following multi-agent architecture:
1. **Memory Agent**: Stores and retrieves user preferences across sessions.
2. **Intent Understanding Agent**: Extracts budget, category, and preferences from natural language.
3. **Product Retrieval Agent**: Fetches and filters product data from an internal CSV dataset.
4. **Multi-Agent Decision System**:
   - *Budget Agent*: Prioritizes the lowest price.
   - *Quality Agent*: Prioritizes the highest rating and best specifications.
   - *Brand Agent*: Prioritizes trusted/preferred brands from user memory.
5. **Final Decision Agent**: Aggregates recommendations from the Decision System to choose the single best product.
6. **Explainability Agent**: Generates a natural language explanation for why the product is recommended.

## Setup Instructions

### 🍎 For macOS / 🐧 Linux:

1. **Create a virtual environment (recommended):**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit application:**
   ```bash
   streamlit run app.py
   ```

### 🪟 For Windows:

1. **Create a virtual environment (recommended):**
   ```cmd
   python -m venv venv
   .\venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```cmd
   pip install -r requirements.txt
   ```

3. **Run the Streamlit application:**
   ```cmd
   streamlit run app.py
   ```

## Usage
- In the sidebar, select an AI provider (Google Gemini) and enter your API key.
- Enter your username to persist your preferences via the Memory Agent.
- Ask for a product (e.g., "I need a gaming laptop under 80000").
- Watch the agents collaborate step-by-step!

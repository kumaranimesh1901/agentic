import sys, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '.')

from core.intent import IntentAgent
from core.retrieval import RetrievalAgent

agent = IntentAgent(llm=None)
ret = RetrievalAgent()

cases = [
    ('phone under 15000', 'phone', 15000),
    ('gaming laptop under 80000', 'laptop', 80000),
    ('noise cancelling headphones under 30000', 'headphone', 30000),
    ('tablet under 40000', 'tablet', 40000),
    ('smartwatch under 50000', 'smartwatch', 50000),
]

print("=" * 60)
all_pass = True
for query, exp_cat, exp_budget in cases:
    intent = agent._fallback_parse(query)
    products = ret.retrieve(intent)
    # All results must be in the expected category
    wrong = [r for _, r in products.iterrows() if r['category'] != exp_cat]
    ok = (intent['category'] == exp_cat and
          intent['budget'] == exp_budget and
          len(wrong) == 0)
    all_pass = all_pass and ok
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] '{query}'")
    print(f"       category={intent['category']}, budget={intent['budget']}, results={len(products)}")
    for _, row in products.iterrows():
        print(f"         [{row['category']:12}] {row['name']:35} Rs.{int(row['price']):,}")
    print()

print("=" * 60)
print("ALL PASS" if all_pass else "SOME TESTS FAILED")

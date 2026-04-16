import sys, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '.')
from core.intent import IntentAgent
from core.retrieval import RetrievalAgent

a = IntentAgent(llm=None)
r = RetrievalAgent()

tests = [
    ('samsung phone', ['Samsung']),
    ('apple laptop under 200000', ['Apple']),
    ('sony headphones under 35000', ['Sony']),
    ('google pixel phone', ['Google']),
    ('phone under 15000', None),  # no brand filter — any brand
]

for q, expected_brands in tests:
    intent = a._fallback_parse(q)
    products = r.retrieve(intent)
    brands = products['brand'].unique().tolist()
    if expected_brands:
        ok = all(any(eb.lower() in b.lower() for b in brands) for eb in expected_brands)
        wrong = [b for b in brands if not any(eb.lower() in b.lower() for eb in expected_brands)]
    else:
        ok = True
        wrong = []
    status = "PASS" if ok and not wrong else "FAIL"
    print(f"[{status}] {q!r:45} -> brands={brands}, results={len(products)}")

print("Done")

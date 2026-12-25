# eval/run_answers.py
import json, re
import query
from embeddings import embed
from database import get_index

def norm(t): return re.sub(r"\s+", " ", t).lower()
REFUSE = ["don't know", "do not know", "not provided", "not mentioned", "cannot", "no information"]

db = get_index("data/airmanual.pdf", embed())
qs = json.load(open("eval/questions2.json", encoding="utf-8"))

IDS={}
if IDS:
    qs=[q for q in qs if q['id'] in IDS]

results = []
for q in qs:
    query.history.clear()
    query.history.extend((h["q"], h["a"]) for h in q.get("history", []))
    out = query.ask(db, q["question"])
    refused = any(r in out["answer"].lower() for r in REFUSE)
    has_text = q["expected_text"] is not None and norm(q["expected_text"]) in norm(out["answer"])
    results.append({**q, **out, "refused": refused, "has_expected": has_text})
    #print(f"\nQ{q['id']}: {out['answer']}\n")

out_file='eval/results_subset.json' if IDS else 'eval/results2.json'
json.dump(results, open(out_file, 'w', encoding='utf-8'), indent=2)
#json.dump(results, open("eval/results.json", "w", encoding="utf-8"), indent=2)
un = [r for r in results if r["type"] == "unanswerable"]
ans = [r for r in results if r["type"] != "unanswerable"]
print("Correct refusals:", sum(r["refused"] for r in un), "/", len(un))
print("False refusals:", sum(r["refused"] for r in ans), "/", len(ans))
print("Contains expected text:", sum(r["has_expected"] for r in ans), "/", sum(r["expected_text"] is not None for r in ans))
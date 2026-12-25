# prints ok if expected response will be found in chunk and in how many chunks, else print missing

import json, re
from embeddings import embed
from database import get_index

def norm(t): return re.sub(r"\s+", " ", t).lower()

db = get_index("data/attention.pdf", embed())
chunks = [norm(d.page_content) for d in db.docstore._dict.values()]
for key in ["41.", "feed-forward", "position-"]:
    for c in chunks:
        i = c.find(key)
        if i != -1:
            print(key, "->", c[max(0, i-60):i+80]); break
questions = json.load(open("eval/questions.json", encoding="utf-8"))

for q in questions:
    if q["expected_text"] is None:
        continue
    hits = sum(norm(q["expected_text"]) in c for c in chunks)
    print(q["id"], "OK" if hits else "MISSING", hits, q["expected_text"])
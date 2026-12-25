# recall@k checks if expected chunk appears in top chunk
import json, re
from embeddings import embed
from database import get_index
from retrieval import hybrid_rerank


def norm(t): return re.sub(r"\s+", " ", t).lower()

db = get_index("data/airmanual.pdf", embed())
qs = [q for q in json.load(open("eval/questions2.json", encoding="utf-8"))
      if q["expected_text"] and q["type"] != "followup"]

KS = [1, 3, 5, 8] #checks if questions' expected response chunk comes in top 1, 3, 5, 8
ranks = []
for q in qs:
    docs = hybrid_rerank(db, q["question"], k=max(KS))
    rank = next((i + 1 for i, d in enumerate(docs)
                 if norm(q["expected_text"]) in norm(d.page_content)), None)
    ranks.append(rank)
    print(q["id"], rank, q["question"])

for k in KS:
    print(f"recall@{k}:", sum(r is not None and r <= k for r in ranks) / len(ranks)) #counts questions whose rank is not None and is at most k, then divides by the total number of questions.
print("MRR:", sum(1 / r for r in ranks if r) / len(ranks)) #The MRR line adds 1/rank for each found question (rank 1 gives 1.0, rank 4 gives 0.25, misses give 0) and divides by the total number of questions.
import re
from embeddings import embed
from database import get_index
from rank_bm25 import BM25Okapi
from retrieval import tok

def norm(t): return re.sub(r"\s+", " ", t).lower()

db = get_index("data/attention.pdf", embed())
q = "How long did it take to train the base model?"
docs = list(db.docstore._dict.values())

bm = BM25Okapi([tok(d.page_content) for d in docs]).get_scores(tok(q))
bm_rank = sorted(range(len(docs)), key=lambda i: -bm[i])
vec = [d.metadata["id"] for d in db.similarity_search(q, k=len(docs))]

for i, d in enumerate(docs):
    if "12 hours" in norm(d.page_content):
        cid = d.metadata["id"]
        print(cid, "| vector rank:", vec.index(cid) + 1, "| bm25 rank:", bm_rank.index(i) + 1)
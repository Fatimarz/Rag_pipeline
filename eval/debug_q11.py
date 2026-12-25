
import re
from embeddings import embed
from database import get_index

def norm(t): return re.sub(r"\s+", " ", t).lower()

db = get_index("data/attention.pdf", embed())
q = "What value of label smoothing was used?"

print("TOP 8:")
for i, d in enumerate(db.similarity_search(q, k=8), 1):
    print(i, d.metadata["id"], norm(d.page_content)[:90])

print("\nCHUNKS CONTAINING 'label smooth':")
for d in db.docstore._dict.values():
    if "label smooth" in norm(d.page_content):
        print(d.metadata["id"])
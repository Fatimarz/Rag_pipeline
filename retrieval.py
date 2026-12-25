import re
from rank_bm25 import BM25Okapi #ranker to rank keywork chunks
from rerank import rerank

def tok(t):
    return re.findall(r"\w+", t.lower()) #lowercase and returns only words

def hybrid_search(db, question, k=8, pool=20):
    docs = list(db.docstore._dict.values())
    bm25=BM25Okapi([tok(d.page_content) for d in docs]) #build index of word count and how rare teh word is
    scores=bm25.get_scores(tok(question)) #give score to each chunk based on query
    order=sorted(range(len(docs)), key=lambda i: -scores[i])[:pool]
    bm_docs=[docs[i] for i in order]
    vec_docs=db.similarity_search(question, k=pool)

    fused={}
    for ranked in (vec_docs, bm_docs):
        for rank, d in enumerate(ranked, 1):
            entry = fused.setdefault(d.metadata['id'], [d,0])
            entry[1]+= 1/(60+rank)
    best = sorted(fused.values(), key=lambda x: -x[1])[:k]
    return [d for d, _ in best]

def hybrid_rerank(db, question, k=8):
    candidates = hybrid_search(db, question, k=40)  # up to 40 chunks
    return rerank(question, candidates, k=k)
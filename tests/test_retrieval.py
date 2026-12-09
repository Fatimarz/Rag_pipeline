# tests/test_retrieval.py
import pytest
from embeddings import embed
from database import get_index

@pytest.mark.integration
def test_bleu_score_retrieval():
    db = get_index("data/attention.pdf", embed())
    docs = db.similarity_search("Bleu Score", k=8)
    for d in docs:
        print(d.metadata["id"], "28.4" in d.page_content)
    assert any("28.4" in d.page_content for d in docs)
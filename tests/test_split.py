from langchain_core.documents import Document
from split import split_documents

def test_chunks_are_not_empty_and_within_size():
    text = "Attention is all you need. " * 200   # fake long text, no PDF needed
    chunks = split_documents([Document(page_content=text, metadata={})])

    assert len(chunks) > 1                              # long text got split
    for c in chunks:
        assert c.page_content.strip() != ""             # no empty chunks
        assert len(c.page_content) <= 800               # within chunk_size
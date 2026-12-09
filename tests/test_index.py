from langchain_core.embeddings import Embeddings
from database import get_index

class FakeEmbeddings(Embeddings):
    def __init__(self):
        self.calls = 0
    def embed_documents(self, texts):
        self.calls += 1
        return [[float(len(t)), 1.0, 0.0, 0.5] for t in texts]
    def embed_query(self, text):
        return [float(len(text)), 1.0, 0.0, 0.5]

def test_get_index_embeds_only_once(tmp_path):
    emb = FakeEmbeddings()
    get_index("data/attention.pdf", emb, index_root=str(tmp_path))
    get_index("data/attention.pdf", emb, index_root=str(tmp_path))
    assert emb.calls == 1
    assert len(list(tmp_path.iterdir())) == 1  
import os
os.environ["HF_HUB_OFFLINE"] = "1"

from langchain_chroma import Chroma
from langchain_core.documents import Document
from embeddings import embed
import faulthandler; faulthandler.enable()

emb = embed()
#print("Embedder:", type(emb))



db = Chroma(collection_name="test", persist_directory="test_chroma_db", embedding_function=emb)
vecs = emb.embed_documents(["hello world"])
print("vectors:", len(vecs), len(vecs[0]))
db._collection.upsert(ids=["1"], documents=["hello world"], embeddings=vecs)
print("done")
print("Chroma embedder:", db._embedding_function)

db.add_documents([Document(page_content="hello world")], ids=["1"])
print("Count:", len(db.get(include=[])["ids"]))
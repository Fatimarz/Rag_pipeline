import os
os.environ["HF_HUB_OFFLINE"] = "1"

from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from embeddings import embed

db = FAISS.load_local("faiss_index", embed(), allow_dangerous_deserialization=True)
llm = ChatOllama(model="llama3.2")

def ask(question):
    docs = db.similarity_search(question, k=5)   # embeds question + finds closest chunks
    context = "\n\n---\n\n".join(d.page_content for d in docs)
    prompt = f"""Answer using only the context below. If the answer isn't there, say you don't know.

Context:
{context}

Question: {question}"""
    print(llm.invoke(prompt).content)
    print("Sources:", {d.metadata["id"] for d in docs})


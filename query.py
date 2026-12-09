import os
os.environ["HF_HUB_OFFLINE"] = "1"

from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from embeddings import embed

db = FAISS.load_local("faiss_index", embed(), allow_dangerous_deserialization=True)
llm = ChatOllama(model="llama3.2", temperature=0)


history = [] #creating list to store previous chat history

def rewrite(question): 
    if not history:
        return question #if nothing in history then return only current question 
    chat = "\n".join(f"User: {q}\nBot: {a}" for q, a in history[-3:]) #combine q and a from history chat
    
    #prompt will take the question from history and will rewrite it using history context so that it will know about context and can respond to 'explain that more'
    prompt = f"""Rewrite the last question as a standalone question using the chat history. Return only the question. 

History:
{chat}

Question: {question}
Standalone question:"""
    return llm.invoke(prompt).content.strip()

def ask(db, user_query):
    question = rewrite(user_query)
    docs = db.similarity_search(question, k=8)
    docs += [d for d in db.docstore._dict.values() if d.metadata["id"] in ("data\\attention.pdf:0:0", "data\\attention.pdf:0:1")]
    context = "\n\n---\n\n".join(d.page_content for d in docs)
    prompt = f"""The context contains excerpts from the user's paper. "This paper" or "the article" means that document. Never say it isn't provided.
Answer using only the context below covering every relevant point. If the answer isn't there, say you don't know.
Context:
{context}

Question: {question}"""
    answer = ""
    for chunk in llm.stream(prompt):
        print(chunk.content, end="", flush=True)
        answer += chunk.content
    print()
    print("Sources:", {d.metadata["id"] for d in docs})
    print(f'Rewritten question {question}')
    history.append((user_query, answer)) #append user question and response in history
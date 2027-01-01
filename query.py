import os
os.environ["HF_HUB_OFFLINE"] = "1"
from retrieval import hybrid_rerank

from langchain_ollama import ChatOllama

llm = ChatOllama(model="llama3.2", temperature=0.1)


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

def split_question(question):
    prompt=f"""Split this into separate questions, one per line. If it asks only one thing, return it unchanged. Return only the questions.
Question: {question}"""
    
    return [line.strip() for line in llm.invoke(prompt).content.split("\n") if line.strip()]

def ask_stream(db, user_query, found):
    docs=[]
    question = rewrite(user_query)
    multi_part=split_question(question)


    k=8 if len(multi_part)==1 else 4
    for part in multi_part:
        docs.extend(hybrid_rerank(db, part, k=k))

    for d in docs:
        page=int(d.metadata['id'].split(':')[1])+1
        found.append(page)

    context = "\n\n---\n\n".join(d.page_content for d in docs)
    print(context)
    prompt = f"""You are answering questions about the user's document. The context below holds excerpts from it, and "this paper", "this document" or "the article" all mean that document.
Answer using only the context, covering every relevant point. If the context has partial information, give what it says instead of refusing. Quote numbers exactly as written, and never calculate new values.
Say "I don't know" only when the context has nothing relevant.

Context:
{context}

Question: {question}"""
    answer = ""
    for chunk in llm.stream(prompt):
        yield chunk.content
        answer += chunk.content
    history.append((user_query, answer)) #append user question and response in history

def ask(db, user_query):
    question = rewrite(user_query)
    docs = hybrid_rerank(db, question, k=8)
    context = "\n\n---\n\n".join(d.page_content for d in docs)
    prompt = f"""You are answering questions about the user's document. The context below holds excerpts from it, and "this paper", "this document" or "the article" all mean that document.
Answer using only the context, covering every relevant point. If the context has partial information, give what it says instead of refusing. Quote numbers exactly as written, and never calculate new values.
Say "I don't know" only when the context has nothing relevant.

Context:
{context}

Question: {question}"""
    answer = ""
    for chunk in llm.stream(prompt):
        print(chunk.content, end="", flush=True)
        answer += chunk.content
    print()
    sources = [d.metadata["id"] for d in docs]
    history.append((user_query, answer)) #append user question and response in history
    return {"answer": answer, "sources": sources, "rewritten": question}
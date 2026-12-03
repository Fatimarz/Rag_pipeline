from loader import load_documents
from split import split_documents
from embeddings import embed
from database import add_to_chroma
import os
from query import ask

os.environ["HF_HUB_OFFLINE"] = "1"

documents=load_documents('data/')
chunks=split_documents(documents)
add_to_chroma(chunks)
while True: 
    user_query=input('Ask anything or press E to end: ')
    if user_query.strip().lower() == 'e':
        break
    ask(user_query)




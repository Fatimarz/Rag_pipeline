from loader import load_documents
from split import split_documents
from embeddings import embed
from database import get_index
import os
from query import ask

os.environ["HF_HUB_OFFLINE"] = "1"

db=get_index("data/airmanual.pdf", embed())
while True: 
    user_query=input('Ask anything or press E to end: ')
    if user_query.strip().lower() == 'e':
        break
    ask(db, user_query)




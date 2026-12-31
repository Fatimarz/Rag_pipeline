from loader import load_documents
from split import split_documents
from embeddings import embed
from database import get_index
import os
from query import ask
from app import get_file

os.environ["HF_HUB_OFFLINE"] = "1"

file=get_file()
db=get_index(file, embed())
while True: 
    #user_query=input('Ask anything or press E to end: ')
    if user_query.strip().lower() == 'e':
        break
    ask(db, user_query)




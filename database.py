import os
import hashlib
from pathlib import Path
from langchain_community.vectorstores import FAISS
from embeddings import embed
from split import split_documents
from loader import load_documents

FAISS_PATH = "faiss_index"

#takes pdf and convert into hash
def file_hash(pdf_path):
    return hashlib.sha256(Path(pdf_path).read_bytes()).hexdigest()[:16]

def calculate_chunk_ids(chunks):
    last_page_id=None
    current_chunk_index=0

    for chunk in chunks:
        source=chunk.metadata.get('source')
        page=chunk.metadata.get('page')
        current_page_id=f'{source}:{page}'

        #if page id is same as last one, increment the index. 

        if current_page_id==last_page_id:
            current_chunk_index+=1
        else:
            current_chunk_index=0

        #calculate the chunk id
        chunk_id=f'{current_page_id}:{current_chunk_index}'
        last_page_id=current_page_id

        #adding it to page meta-data
        chunk.metadata['id']=chunk_id
        
    return chunks

#checks for folder if it exists, return it else, create chunks split embed it and save in local folder 
def get_index(pdf_path, emb, index_root="indexes"):
    model = getattr(emb, "model_name", "test").split("/")[-1]  # model's short name
    folder = Path(index_root) / f"{file_hash(pdf_path)}_{model}"
    if folder.exists():
        return FAISS.load_local(str(folder), emb, allow_dangerous_deserialization=True)
    chunks = calculate_chunk_ids(split_documents(load_documents(pdf_path)))
    db = FAISS.from_documents(chunks, emb, ids=[c.metadata["id"] for c in chunks])
    db.save_local(str(folder))
    return db




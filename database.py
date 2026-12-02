import os
from langchain_community.vectorstores import FAISS
from embeddings import embed

FAISS_PATH = "faiss_index"

def add_to_chroma(chunks):  # same name, so main.py stays unchanged
    chunks = calculate_chunk_ids(chunks)
    emb = embed()
    if os.path.exists(FAISS_PATH):
        db = FAISS.load_local(FAISS_PATH, emb, allow_dangerous_deserialization=True)
        existing = set(db.docstore._dict.keys())
    else:
        db, existing = None, set()
    print(f"Existing documents: {len(existing)}")
    new = [c for c in chunks if c.metadata["id"] not in existing]
    if not new:
        print("No new documents to add!"); return
    ids = [c.metadata["id"] for c in new]
    if db is None:
        db = FAISS.from_documents(new, emb, ids=ids)
    else:
        db.add_documents(new, ids=ids)
    db.save_local(FAISS_PATH)
    print(f"Added {len(new)} documents")

# keep your calculate_chunk_ids function below, unchanged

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




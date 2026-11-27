from langchain_chroma import Chroma
from embeddings import embed
from langchain_core.documents import Document

CHROMA_PATH="chroma"
DATA_PATH="data"


def add_to_chroma(chunks: list[Document]):
    db=Chroma(
        persist_directory=CHROMA_PATH, embedding_function=embed()
    )

    #calculate page IDs
    chunk_with_ids=calculate_chunk_ids(chunks)

    #add or update documents
    existing_items=db.get(include=[]) 
    existing_ids=set(existing_items['ids'])
    print(f'Number of existing documents in database: {len(existing_ids)}')

    #only add documents that dont exist in db
    new_chunks=[]
    for chunk in chunk_with_ids:
        if chunk.metadata['id'] not in existing_ids:
            new_chunks.append(chunk)

    if len(new_chunks):
        print(f'Adding new documents: {len(new_chunks)}')
        new_chunk_ids=[chunk.metadata['id'] for chunk in new_chunks]
        db.add_documents(new_chunks, ids=new_chunk_ids)
        db.persist()
    else:
        print('no new documents to add !!!')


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




from loader import load_documents
from split import split_documents
from embeddings import embed
from database import add_to_chroma

documents=load_documents('data/')
#print(documents)
chunks=split_documents(documents)
#print(chunks[0])
text_embeddings=embed(chunks)
#print(text_embeddings)
add_to_chroma(text_embeddings)



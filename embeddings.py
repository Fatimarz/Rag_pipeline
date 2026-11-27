from langchain_huggingface import HuggingFaceEmbeddings

#step 3: creating embeddings
def embed(chunks):
    embedding_model=HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        cache_folder="./models"
    )
    return embedding_model.embed_documents(
        [chunk.page_content for chunk in chunks]
    )


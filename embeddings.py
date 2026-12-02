from langchain_huggingface import HuggingFaceEmbeddings

#step 3: creating embeddings
def embed():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        cache_folder=r"C:\learning\Rag\models",
        
    )
    
if __name__ == "__main__":
    print(type(embed()))
from langchain_community.document_loaders import PyPDFLoader

def load_documents(pdf_path):
    return PyPDFLoader(pdf_path).load()
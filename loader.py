from langchain_community.document_loaders import PyPDFDirectoryLoader

#step 1
def load_documents(data_path):
    document_loader=PyPDFDirectoryLoader(data_path)
    return document_loader.load() #it will return document object for each page(containing metadata, extracted text)
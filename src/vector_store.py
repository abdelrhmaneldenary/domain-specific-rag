import os
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from src.chunking import load_and_chunk_pdfs

# Dimension size: 384 
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
DB_PATH = "./models/faiss_index"

def create_vector_db():
    
    
    chunks = load_and_chunk_pdfs()
    
    if not chunks:
        print(" No chunks found. Check your data folder!")
        return

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    vector_store = FAISS.from_documents(documents=chunks, embedding=embeddings)

    vector_store.save_local(DB_PATH)
    

if __name__ == "__main__":
    create_vector_db()
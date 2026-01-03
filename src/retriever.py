from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

DB_PATH = "./models/faiss_index"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

def get_vector_store():
    
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    

    vector_store = FAISS.load_local(
        DB_PATH, 
        embeddings, 
        allow_dangerous_deserialization=True
    )
    return vector_store

def test_retrieval():

    vector_store = get_vector_store()
    
    query = "What are the rules for grading?" 
    

    results = vector_store.similarity_search(query, k=3)

    
    for i, doc in enumerate(results):
        print(f"--- Result {i+1} ---")
        print(doc.page_content ) 
        print("\n")

if __name__ == "__main__":
    test_retrieval()
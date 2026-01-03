import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_PATH = "./data/"
CHUNK_SIZE = 1000  
CHUNK_OVERLAP = 100 

def load_and_chunk_pdfs():
    pdf_files = [f for f in os.listdir(DATA_PATH) if f.endswith(".pdf")]
    if not pdf_files:
        print("Error: No PDF found in /data/ folder. Please add your handbook.")
        return []

    print(f"📄 Found {len(pdf_files)} PDF(s). Processing...")
    
    all_chunks = []
    
    for file in pdf_files:
        pdf_path = os.path.join(DATA_PATH, file)
        
        loader = PyPDFLoader(pdf_path)
        raw_pages = loader.load()
        print(f"   - {file}: Loaded {len(raw_pages)} pages.")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ".", " ", ""] 
        )

        chunks = text_splitter.split_documents(raw_pages)
        all_chunks.extend(chunks)

    print(f"Total: Created {len(all_chunks)} chunks from {len(pdf_files)} file(s).")
    
    if all_chunks:
        print("\n--- 🔍 Sample Chunk (Chunk #5) ---")
        print(all_chunks[5].page_content) 
        print("----------------------------------\n")

    return all_chunks

if __name__ == "__main__":
    load_and_chunk_pdfs()
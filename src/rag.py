import os
import re
from unsloth import FastLanguageModel
from src.retriever import get_vector_store

# -------------------------------
# Configuration
# -------------------------------
# Path to your locally cached base model (Meta-LLaMA 3.1-8B)
BASE_MODEL = "/media/denary/Academic/AI/domain-specific-rag/models/meta-llama-3.1-8B"

# LoRA adapter folder (your fine-tuned weights)
LORA_PATH = "/media/denary/Academic/AI/domain-specific-rag/ejustlora"

# Maximum sequence length for model input
MAX_SEQ_LENGTH = 512

# -------------------------------
# Text cleaning functions
# -------------------------------
def clean_text(text: str) -> str:
    """Remove page numbers and collapse extra newlines"""
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def remove_repetitions(text: str) -> str:
    """Remove stuttering/repeated last sentence"""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    if len(sentences) > 1 and sentences[-1] == sentences[-2]:
        return " ".join(sentences[:-1])
    return text

# -------------------------------
# Load model + tokenizer
# -------------------------------
print("🦥 Loading fine-tuned LLaMA + LoRA adapter...")
model, tokenizer = FastLanguageModel.from_pretrained(
    BASE_MODEL,
    max_seq_length=MAX_SEQ_LENGTH,
    prefer_4bit=True,       # Only if your GPU supports 4-bit; else remove this
    lora_weights=LORA_PATH  # Load your fine-tuned LoRA adapter
)
print("✅ Model and tokenizer loaded successfully.")

# -------------------------------
# RAG pipeline
# -------------------------------
def rag_pipeline(question: str) -> str:
    """Run a Retrieval-Augmented Generation pipeline for a question."""
    print(f"🤔 Thinking about: '{question}'")
    
    # 1. Retrieval
    vector_store = get_vector_store()
    docs = vector_store.similarity_search(question, k=3)
    cleaned_docs = [clean_text(doc.page_content) for doc in docs]
    context_text = "\n\n".join(cleaned_docs)

    # 2. System prompt
    system_instruction = """You are a strict University Administrator Assistant.

GUIDELINES:
1. Answer ONLY based on the text inside the <context> tags.
2. If the answer is not explicitly in the <context>, state "I do not have that information."
3. Format output clearly.
"""

    user_message = f"""<context>
{context_text}
</context>

Question: {question}

Answer:"""

    # 3. Generate answer
    response = model.chat(
        messages=[
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_message}
        ],
        max_tokens=512,
        temperature=0.01
    )

    # 4. Post-process
    answer = response.choices[0].message.content
    for token in ["User:", "Question:", "<context>"]:
        if token in answer:
            answer = answer.split(token)[0]

    return remove_repetitions(answer.strip())

# -------------------------------
# Example
# -------------------------------
if __name__ == "__main__":
    question = "What are the grading rules?"
    answer = rag_pipeline(question)
    print("\n-------------------------------------------------")
    print("🤖 AI Answer:")
    print(answer)
    print("-------------------------------------------------")

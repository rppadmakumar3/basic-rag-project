import os
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

def load_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

def chunk_text(text, chunk_size=500):
    words = text.split()
    return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]

def build_faiss(chunks):
    embeddings = embed_model.encode(chunks)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))
    return index

def save_index(index, chunks, file_path="vector_store"):
    os.makedirs(file_path, exist_ok=True)
    faiss.write_index(index, os.path.join(file_path, "index.faiss"))
    with open(os.path.join(file_path, "chunks.pkl"), "wb") as f:
        pickle.dump(chunks, f)

if __name__ == "__main__":
    pdf_path = input("Enter PDF file name : ").strip()
    text = load_pdf(pdf_path)
    chunks = chunk_text(text)
    index = build_faiss(chunks)
    save_index(index, chunks)
    print("✅ Vector index and chunks saved in 'vector_store/'")
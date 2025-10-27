from sentence_transformers import SentenceTransformer
import faiss
import pickle
import numpy as np

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

def load_index(path="vector_store"):
    index = faiss.read_index(f"{path}/index.faiss")
    with open(f"{path}/chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    return index, chunks

def retrieve_relevant_chunks(query, index, chunks, top_k=3):
    query_vec = embed_model.encode([query])
    distances, indices = index.search(np.array(query_vec), top_k)
    return [chunks[i] for i in indices[0]]

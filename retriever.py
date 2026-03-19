import os
import faiss
import pickle
import numpy as np
from embedder import embed_text

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

index = faiss.read_index(os.path.join(BASE_DIR, "vector.index"))

with open(os.path.join(BASE_DIR, "chunks.pkl"), "rb") as f:
    chunks = pickle.load(f)

def retrieve(query, k=3):
    query_vector = embed_text(query).astype('float32')
    query_vector = np.array([query_vector])
    distances, indices = index.search(query_vector, k)
    return [chunks[i] for i in indices[0]]
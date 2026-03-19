from sentence_transformers import SentenceTransformer
import numpy as np  

model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")

def embed_text(text):
    vector = model.encode(text)
    return np.array(vector, dtype=np.float32)
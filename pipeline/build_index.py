

import os
import sys
import faiss
import numpy as np
import pickle
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from loader import load_pdf
from chunker import chunk_text
from embedder import embed_text
text = load_pdf("C:/Users/gdkie/Documents/rag/data/food_description_dataset.pdf")
chunks = chunk_text(text)
embeddings = [embed_text(chunk) for chunk in chunks]

dimension = len(embeddings[0])

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings, dtype=np.float32))
faiss.write_index(index, os.path.join(BASE_DIR, "vector.index"))

with open(os.path.join(BASE_DIR, "chunks.pkl"), "wb") as f:
    pickle.dump(chunks, f)

print(f"Saved {len(chunks)} chunks and FAISS index to {BASE_DIR}")

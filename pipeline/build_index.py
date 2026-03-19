

import os
import sys
import faiss
import numpy as np
import pickle
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from loader import load_pdf
from chunker import chunk_text
from embedder import embed_text
from google import genai
from dotenv import load_dotenv
import time

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

text = load_pdf("C:/Users/gdkie/Documents/rag/data/food_description_dataset.pdf")
chunks = chunk_text(text)

print(f"Embedding {len(chunks)} chunks...")
embeddings = []
batch_size = 50
for i in range(0, len(chunks), batch_size):
    batch = chunks[i:i + batch_size]
    while True:
        try:
            res = client.models.embed_content(
                model="models/gemini-embedding-001",
                contents=batch
            )
            for e in res.embeddings:
                embeddings.append(e.values)
            break
        except Exception as e:
            print(f"Error logic trigger: {e}. Sleeping 20s...")
            time.sleep(20)
    time.sleep(2)  # Avoid rate limit




dimension = len(embeddings[0])

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings, dtype=np.float32))
faiss.write_index(index, os.path.join(BASE_DIR, "vector.index"))

with open(os.path.join(BASE_DIR, "chunks.pkl"), "wb") as f:
    pickle.dump(chunks, f)

print(f"Saved {len(chunks)} chunks and FAISS index to {BASE_DIR}")

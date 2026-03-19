import os
import numpy as np
from google import genai
from dotenv import load_dotenv

# Ensure environment variables (like GEMINI_API_KEY) are loaded
load_dotenv()

# Initialize the Gemini GenAI client
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def embed_text(text):
    """
    Generates a 768-dimensional text embedding using Google Gemini API.
    """
    response = client.models.embed_content(
        model="models/gemini-embedding-001",
        contents=text
    )
    return np.array(response.embeddings[0].values, dtype=np.float32)
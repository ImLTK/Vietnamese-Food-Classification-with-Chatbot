import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from rag_chatbot import ask_rag
print("RAG Chatbot Ready")
while True:
    query = input("\nAsk: ")
    if query.lower() == "exit":
        break
    answer = ask_rag(query)
    print("\nAnswer:\n")
    print(answer)
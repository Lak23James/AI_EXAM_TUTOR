# Embedding generator using Sentence Transformers
import os
from typing import List
from sentence_transformers import SentenceTransformer
from app.config import settings

class Embedder:
    def __init__(self):
        # Load the free, local embedding model specified in our config
        # Default is 'all-MiniLM-L6-v2' which is fast, accurate, and lightweight
        model_name = settings.EMBEDDING_MODEL_NAME
        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        print("Embedding model loaded successfully!")

    def get_embedding(self, text: str) -> List[float]:
        """
        Generates a single vector embedding for a piece of text (e.g., a search query).
        """
        # encode() returns a numpy array, we convert it to a standard python list for Qdrant
        embedding = self.model.encode(text)
        return embedding.tolist()

    def get_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generates vector embeddings for a list of text chunks simultaneously.
        This is much faster than doing it one by one in a loop!
        """
        # Batch processing is highly optimized in sentence-transformers
        embeddings = self.model.encode(texts)
        return [emb.tolist() for emb in embeddings]

# Example usage:
if __name__ == "__main__":
    embedder = Embedder()
    sample_text = "What is the powerhouse of the cell?"
    vector = embedder.get_embedding(sample_text)
    print(f"Generated vector of length: {len(vector)} dimensions.")
    print(f"First 5 numbers of the vector: {vector[:5]}")

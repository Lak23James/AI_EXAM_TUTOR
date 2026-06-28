import os
import uuid
from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct, Filter

_client_instance = None

class QdrantStore:
    def __init__(self):
        global _client_instance
        if _client_instance is None:
            # We use local disk storage so the database persists across restarts
            # It creates a folder called 'qdrant_db' inside the 'data' directory
            db_path = os.path.join(os.getcwd(), "data", "qdrant_db")
            os.makedirs(db_path, exist_ok=True)
            _client_instance = QdrantClient(path=db_path)
        self.client = _client_instance
        print("Connected to Local Qdrant Database.")

    def create_collection_if_not_exists(self, collection_name: str, vector_size: int = 384):
        """
        Creates the Master DB collection if it doesn't exist.
        Vector size must exactly match your embedding model (e.g., 384 for all-MiniLM-L6-v2).
        """
        if not self.client.collection_exists(collection_name=collection_name):
            print(f"Creating new Qdrant collection: {collection_name}...")
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
            print("Collection created successfully!")
        else:
            print(f"Collection '{collection_name}' already exists.")

    def upsert_chunks(self, collection_name: str, chunks: List[str], embeddings: List[List[float]], metadata: List[Dict[str, Any]]):
        """
        Pairs the text chunks, their vector embeddings, and their metadata tags (like user_id)
        and inserts them into the database.
        """
        points = []
        for i in range(len(chunks)):
            # Create a unique ID for each chunk
            point_id = str(uuid.uuid4())
            
            # The payload is where we store the actual text and all metadata tags
            payload = {
                "text": chunks[i],
                **metadata[i]  # Unpack tags like 'source_type', 'user_id', 'topic'
            }
            
            points.append(
                PointStruct(id=point_id, vector=embeddings[i], payload=payload)
            )

        self.client.upsert(
            collection_name=collection_name,
            points=points
        )
        print(f"Successfully saved {len(points)} chunks into '{collection_name}'.")

    def search(self, collection_name: str, query_vector: List[float], limit: int = 5, filter_conditions: Filter = None):
        """
        Searches the database. We can pass 'filter_conditions' to restrict
        the search (e.g., only search where user_id == "123").
        """
        search_result = self.client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=limit,
            query_filter=filter_conditions
        )
        return search_result.points

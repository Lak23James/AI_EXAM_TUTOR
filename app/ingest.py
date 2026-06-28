import os
from ingestion.loader import DocumentLoader
from ingestion.chunker import TextChunker
from rag.embedder import Embedder
from vectorstore.qdrant_client import QdrantStore

def ingest_document(filepath: str, collection_name: str, source_type: str, user_id: str = "system"):
    """
    The master ingestion pipeline.
    Takes a file, parses it, chunks it, embeds it, and saves it to Qdrant.
    """
    print(f"\n--- Starting Ingestion Pipeline for: {filepath} ---")
    
    # 1. Load the Document (Omni-Parser handles PDFs or TXTs)
    loader = DocumentLoader()
    print("[1/5] Loading document...")
    raw_text = loader.load_file(filepath)
    if not raw_text.strip():
        print("Error: Document is empty or could not be parsed.")
        return
    print(f"      -> Loaded {len(raw_text)} characters of text.")
    
    # 2. Chunk the Text
    chunker = TextChunker(chunk_size=1000, chunk_overlap=200)
    print("[2/5] Chunking text...")
    chunks = chunker.split_text(raw_text)
    print(f"      -> Created {len(chunks)} chunks.")
    
    # 3. Generate Embeddings
    embedder = Embedder()
    print("[3/5] Generating vector embeddings (this may take a moment)...")
    embeddings = embedder.get_embeddings_batch(chunks)
    print(f"      -> Generated {len(embeddings)} vectors of dimension {len(embeddings[0])}.")
    
    # 4. Prepare Metadata
    print("[4/5] Attaching metadata tags...")
    metadata = []
    for _ in chunks:
        metadata.append({
            "source_file": os.path.basename(filepath),
            "source_type": source_type,  # e.g., 'master_textbook' or 'student_notes'
            "user_id": user_id           # e.g., 'system' or 'student_123'
        })
        
    # 5. Save to Qdrant Database
    db = QdrantStore()
    
    print("[5/5] Saving to Master Database...")
    # Dynamically match the database vector size to whatever the Embedder output
    db.create_collection_if_not_exists(collection_name=collection_name, vector_size=len(embeddings[0]))
    
    db.upsert_chunks(
        collection_name=collection_name,
        chunks=chunks,
        embeddings=embeddings,
        metadata=metadata
    )
    print("\n--- Ingestion Complete! Your document is now ready to be searched. ---")

# Example usage for testing:
if __name__ == "__main__":
    # Create a dummy test file in the data folder if we don't have a PDF handy
    test_file = os.path.join("data", "sample_textbook.txt")
    if not os.path.exists(test_file):
        with open(test_file, "w", encoding="utf-8") as f:
            f.write("This is a Master Syllabus textbook on Metallurgy.\n\n"
                    "The Eutectoid temperature of carbon steel is exactly 727 degrees Celsius. "
                    "At this temperature, austenite transforms into pearlite. "
                    "If a student says it is 927 degrees, they are absolutely incorrect.")
            
    # Run the pipeline!
    ingest_document(
        filepath=test_file,
        collection_name="stem_master_db",
        source_type="master_textbook",
        user_id="system"
    )

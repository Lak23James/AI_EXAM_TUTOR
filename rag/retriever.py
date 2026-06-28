import os
from typing import List, Dict, Any, Optional
from rag.embedder import Embedder
from vectorstore.qdrant_client import QdrantStore
from qdrant_client.http.models import Filter
from google import genai

class AgenticRetriever:
    def __init__(self):
        self.embedder = Embedder()
        self.db = QdrantStore()
        # Initialize Gemini for the "Agentic" part (Query Rewriting)
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        
    def _generate_multi_queries(self, original_query: str) -> List[str]:
        """Agentic Step: Asks Gemini to rewrite the query into 3 better search variations."""
        prompt = (
            f"You are an expert academic search assistant. Your task is to rewrite the following student query "
            f"into 3 highly specific, optimized search queries for a textbook vector database.\n"
            f"Student Query: {original_query}\n"
            f"Output ONLY the 3 queries separated by newlines, no other text."
        )
        try:
            response = self.client.models.generate_content(
                model='gemini-2.5-flash',
                contents=prompt
            )
            queries = [q.strip() for q in response.text.split('\n') if q.strip()]
            # Ensure the original query is always included as a safety net
            if original_query not in queries:
                queries.append(original_query)
            return queries[:4] # Keep top 4 max
        except Exception as e:
            print(f"[AgenticRetriever] Error generating multi-queries: {e}")
            return [original_query]

    def search(self, collection_name: str, query: str, limit: int = 5, filter_conditions: Optional[Filter] = None) -> str:
        """
        The Agentic RAG Search:
        1. Generates multiple query variations (Multi-Query).
        2. Searches Qdrant for all variations.
        3. Deduplicates and formats the top results.
        """
        print(f"\n[AgenticRetriever] Original Query: '{query}'")
        
        # 1. Agentic Query Rewriting
        search_queries = self._generate_multi_queries(query)
        print(f"[AgenticRetriever] LLM expanded query into {len(search_queries)} search variations.")
        
        unique_results = {} # Use dict to deduplicate by Qdrant point ID
        
        # 2. Search for each variation
        for q in search_queries:
            query_vector = self.embedder.get_embedding(q)
            results = self.db.search(
                collection_name=collection_name,
                query_vector=query_vector,
                limit=limit, # Get top N for each variation
                filter_conditions=filter_conditions
            )
            for r in results:
                # If we found the same chunk with a different query, keep the highest score
                if r.id not in unique_results or r.score > unique_results[r.id].score:
                    unique_results[r.id] = r
                
        # Sort all unique chunks by their relevance score descending
        sorted_results = sorted(unique_results.values(), key=lambda x: x.score, reverse=True)
        
        # Keep only the absolute best chunks across all variations
        top_results = sorted_results[:limit]
        
        # 3. Format Context for the LangGraph agents
        if not top_results:
            print("[AgenticRetriever] No relevant chunks found.")
            return ""
            
        context_chunks = []
        for result in top_results:
            text = result.payload.get("text", "")
            source = result.payload.get("source_type", "unknown source")
            score = result.score
            chunk_str = f"--- Source: {source} (Relevance Score: {score:.2f}) ---\n{text}\n"
            context_chunks.append(chunk_str)
            
        final_context = "\n".join(context_chunks)
        print(f"[AgenticRetriever] Successfully retrieved the absolute best {len(top_results)} chunks.")
        return final_context

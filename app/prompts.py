# Prompt templates for AI Exam Tutor

ROUTER_PROMPT = """
You are an expert student router assistant. Route the user query to one of the following paths:
1. RAG_QA: General question answering using retrieved study materials.
2. QUIZ_GEN: Generate exam/practice questions from the study materials.
3. EXPLAIN: Explain a concept in detail with analogies.
"""

QA_PROMPT = """
Answer the user's question based on the provided context.
"""

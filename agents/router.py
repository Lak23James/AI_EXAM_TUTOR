import os
from typing import TypedDict, Annotated, List, Optional
from langgraph.graph import StateGraph, END
from google import genai
from rag.retriever import AgenticRetriever
from qdrant_client.http.models import Filter, FieldCondition, MatchValue

class AgentState(TypedDict):
    query: str
    context: str           
    source_type: str       
    user_id: str           
    final_answer: str      
    flowchart_code: str    
    audit_report: List[str] 
    next_node: str         

class TutorOrchestrator:
    def __init__(self):
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        # Give the Brain access to the Database via our Agentic Retriever
        self.retriever = AgenticRetriever()
        self.master_db_name = "stem_master_db"

    def _call_gemini(self, prompt: str) -> str:
        """Helper to cleanly call the LLM."""
        try:
            response = self.client.models.generate_content(
                model='gemini-2.5-flash',
                contents=prompt
            )
            return response.text
        except Exception as e:
            return f"Error connecting to LLM: {str(e)}"
    # The Specialized Agent Nodes
    def supervisor_router(self, state: AgentState):
        print("\n-> [Router] Analyzing query to determine correct agent path...")
        query = state.get("query", "").lower()
        
        if "draw" in query or "flowchart" in query or "step" in query:
            return {"next_node": "flowchart_agent"}
        if "past paper" in query or "pyq" in query:
            return {"next_node": "pyq_agent"}
        if "my notes" in query or "summarize" in query:
            return {"next_node": "notebook_agent"}
        if "audit" in query or "check my notes" in query:
            return {"next_node": "auditor_agent"}
        else:
            return {"next_node": "syllabus_agent"}

    def syllabus_agent(self, state: AgentState):
        print("-> [Syllabus Agent] Searching Master DB for official facts...")
        query = state["query"]
        
        # Security Filter: Only look at the verified textbook, ignore student notes
        f = Filter(must=[FieldCondition(key="source_type", match=MatchValue(value="master_textbook"))])
        context = self.retriever.search(self.master_db_name, query, limit=4, filter_conditions=f)
        
        # Self-Updating Fallback Logic
        if not context:
            print("-> [Syllabus Agent] Fact not found in DB. Falling back to Internet/General Knowledge.")
            return {"next_node": "internet_fallback_agent"}
            
        # The Zero-Hallucination Prompt
        prompt = (
            f"You are a strict, expert university STEM tutor. Answer the student's question using ONLY the provided Master Syllabus text below.\n"
            f"If the attached text does not contain the answer, you must refuse to answer. Do not guess.\n\n"
            f"--- Master Syllabus Text ---\n{context}\n\n"
            f"Student Question: {query}"
        )
        answer = self._call_gemini(prompt)
        return {"final_answer": answer, "context": context, "next_node": "end"}

    def flowchart_agent(self, state: AgentState):
        print("-> [Flowchart Agent] Generating dynamic Mermaid.js visuals...")
        query = state["query"]
        context = self.retriever.search(self.master_db_name, query, limit=3)
        
        # The Mermaid Generation Prompt
        prompt = (
            f"You are an expert data visualization engineer. The student asked for a flowchart about: '{query}'.\n"
            f"Use the following textbook context to figure out the process steps: \n{context}\n\n"
            f"Output ONLY valid Mermaid.js graph code (e.g., graph TD; A-->B;). Do NOT output markdown ticks or conversational text."
        )
        mermaid_code = self._call_gemini(prompt)
        return {"flowchart_code": mermaid_code.strip(), "final_answer": "Here is your dynamic visual flowchart."}

    def pyq_agent(self, state: AgentState):
        print("-> [PYQ Engine] Activating Past Paper database filters...")
        return {"source_type": "pyq", "next_node": "syllabus_agent"}

    def notebook_agent(self, state: AgentState):
        print("-> [Notebook Vault] Accessing the student's isolated personal notes...")
        user_id = state.get("user_id", "system")
        query = state["query"]
        
        # Security Filter: Only look at this specific student's notes
        f = Filter(must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))])
        context = self.retriever.search(self.master_db_name, query, limit=4, filter_conditions=f)
        
        prompt = (
            f"You are a helpful tutor reading a student's personal class notes. Answer their question based ONLY on their uploaded notes.\n\n"
            f"--- Student's Personal Notes ---\n{context}\n\n"
            f"Student Question: {query}"
        )
        answer = self._call_gemini(prompt)
        return {"final_answer": answer}

    def auditor_agent(self, state: AgentState):
        print("-> [Cross-Examination Auditor] Verifying student notes against the Master Syllabus...")
        notes_to_audit = state["query"] # The uploaded notes are passed as the query here
        
        # 1. Search the Master DB for whatever concepts the student is talking about
        f = Filter(must=[FieldCondition(key="source_type", match=MatchValue(value="master_textbook"))])
        master_facts = self.retriever.search(self.master_db_name, notes_to_audit, limit=5, filter_conditions=f)
        
        # 2. The Strict Auditor Prompt
        prompt = (
            f"You are a harsh University Grading Auditor. Compare the 'Student Notes' against the 'Verified Master Facts'.\n"
            f"Identify any factual errors, incorrect formulas, or misunderstandings in the student's notes.\n\n"
            f"--- Verified Master Facts ---\n{master_facts}\n\n"
            f"--- Student Notes ---\n{notes_to_audit}\n\n"
            f"Output a highly critical report. State what is correct, and specifically list every error found in the notes."
        )
        report = self._call_gemini(prompt)
        return {"audit_report": [report], "final_answer": "Audit Complete. Please review the warning banners."}

    def internet_fallback_agent(self, state: AgentState):
        print("-> [Internet Fallback] Teaching a topic outside the current syllabus...")
        prompt = (
            f"The student asked: '{state['query']}'. This topic was not found in their university syllabus.\n"
            f"Provide a helpful, factual answer based on your general knowledge.\n"
            f"You MUST start your exact response with this warning banner in bold: '**WARNING: This topic is not covered in your official Master Syllabus.**'\n"
        )
        answer = self._call_gemini(prompt)
        return {"final_answer": answer}

    # ==========================================
    # Graph Compilation
    # ==========================================
    def build_graph(self):
        workflow = StateGraph(AgentState)

        workflow.add_node("router", self.supervisor_router)
        workflow.add_node("syllabus_agent", self.syllabus_agent)
        workflow.add_node("flowchart_agent", self.flowchart_agent)
        workflow.add_node("pyq_agent", self.pyq_agent)
        workflow.add_node("notebook_agent", self.notebook_agent)
        workflow.add_node("auditor_agent", self.auditor_agent)
        workflow.add_node("internet_fallback_agent", self.internet_fallback_agent)

        workflow.set_entry_point("router")

        def route(state):
            return state["next_node"]

        workflow.add_conditional_edges(
            "router",
            route,
            {
                "syllabus_agent": "syllabus_agent",
                "flowchart_agent": "flowchart_agent",
                "pyq_agent": "pyq_agent",
                "notebook_agent": "notebook_agent",
                "auditor_agent": "auditor_agent"
            }
        )

        # Dynamic Fallback: If syllabus agent finds nothing, it routes to fallback
        workflow.add_conditional_edges(
            "syllabus_agent",
            lambda s: s.get("next_node", "end"),
            {
                "internet_fallback_agent": "internet_fallback_agent",
                "end": END
            }
        )

        workflow.add_edge("pyq_agent", "syllabus_agent")
        workflow.add_edge("flowchart_agent", END)
        workflow.add_edge("notebook_agent", END)
        workflow.add_edge("auditor_agent", END)
        workflow.add_edge("internet_fallback_agent", END)

        self.app = workflow.compile()
        return self.app

# Quick test execution
if __name__ == "__main__":
    orchestrator = TutorOrchestrator()
    graph = orchestrator.build_graph()
    print("\n[TEST] Asking the Tutor about Thermodynamics...")
    result = graph.invoke({"query": "What is the Eutectoid temperature?", "user_id": "system"})
    print("\n--- Final Answer ---")
    print(result.get("final_answer"))

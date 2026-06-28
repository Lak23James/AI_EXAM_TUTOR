import os
import shutil
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from typing import Optional
import uvicorn

# Import our backend logic
from agents.router import TutorOrchestrator
from app.ingest import ingest_document

app = FastAPI(title="AI Exam Tutor API")

# Initialize the LangGraph Brain once at startup
print("Initializing AI Exam Tutor Brain...")
orchestrator = TutorOrchestrator()
graph = orchestrator.build_graph()
print("Backend Ready.")

class ChatRequest(BaseModel):
    query: str
    user_id: str = "system"

@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    """
    Receives a question from the UI, passes it through the LangGraph agents,
    and returns the final answer, any visual diagrams, and any audit reports.
    """
    try:
        # Run the query through our LangGraph multi-agent system
        result = graph.invoke({"query": req.query, "user_id": req.user_id})
        
        return {
            "answer": result.get("final_answer", "Error: No answer generated."),
            "flowchart_code": result.get("flowchart_code", ""),
            "audit_report": result.get("audit_report", [])
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload")
async def upload_endpoint(
    file: UploadFile = File(...),
    source_type: str = Form(...), # e.g., 'master_textbook', 'student_notes', 'pyq'
    user_id: str = Form("system")
):
    """
    Receives a PDF/TXT from the UI, saves it locally, and triggers
    the master RAG ingestion pipeline to embed it into Qdrant.
    """
    try:
        # Save the uploaded file temporarily
        os.makedirs("data/uploads", exist_ok=True)
        file_path = f"data/uploads/{file.filename}"
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Trigger the master ingestion pipeline!
        ingest_document(
            filepath=file_path,
            collection_name="stem_master_db",
            source_type=source_type,
            user_id=user_id
        )
        
        return {"status": "success", "message": f"Successfully ingested {file.filename} into Master DB as {source_type}."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

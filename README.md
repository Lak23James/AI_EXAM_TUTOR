# 🎓 AI Exam Tutor (Agentic RAG)

## The Story Behind the Project

Like many students, I found myself drowning in a sea of textbooks, scattered notes, and past year papers (PYQs) every semester. I wanted a way to bring all of my study materials into one place, but I didn't just want a simple search tool—I wanted an intelligent tutor that could actually understand the curriculum, cross-examine my personal notes for mistakes, and draw flowcharts to explain complex concepts. 

At the same time, I was incredibly curious to explore the cutting edge of AI: **Retrieval-Augmented Generation (RAG)** and **Agentic AI workflows**. I wanted to build something that didn't just blindly pass queries to an LLM, but instead routed them through a smart "Brain" to specialized agents depending on what I was asking. 

So, I built the **AI Exam Tutor**.

This project is my hands-on exploration of how Agentic AI can revolutionize education. It’s designed to help students like myself study smarter, without the fear of AI hallucinations giving us wrong answers on test day.

---

## 🌟 What It Actually Does

This isn't a wrapper around ChatGPT. The AI Exam Tutor uses a sophisticated multi-agent LangGraph architecture to provide a personalized, zero-hallucination study experience.

- **Omni-Parser & AI Track:** Extracts text from standard PDFs *and* parses complex diagrams/math from image-heavy documents using Gemini Vision.
- **Qdrant Master DB:** Uses metadata "sticky notes" to filter and organize knowledge into distinct silos (Textbooks vs. Student Notes vs. Past Papers) within a single fast local database.
- **Agentic Retriever:** Intercepts student queries and expands them dynamically via Gemini to guarantee high-recall vector search.
- **The LangGraph Brain:** A routing supervisor that directs your questions to specialized agents:
  - `Syllabus Tutor`: Factual answering strictly bound to official textbooks (Zero Hallucination).
  - `Auditor Agent`: Cross-examines your messy personal notes against the textbook to find and highlight errors.
  - `Flowchart Agent`: Analyzes processes and dynamically generates interactive Mermaid.js visual diagrams.
- **FastAPI Backend & Streamlit UI:** A clean frontend with drag-and-drop document ingestion and interactive chat, powered by a robust Python backend.

---

## 🚀 Setup & Installation

If you want to run this locally and study smarter, here is how to set it up:

### 1. Create a Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Mac/Linux
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
pip install fastapi uvicorn python-multipart streamlit
```

### 3. Set Environment Variables
Create a `.env` file in the root directory and add your Gemini API key (you can get a free one from Google AI Studio):
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

## 🎮 How to Run

You need two terminal windows to run both the backend API and the frontend UI.

**Terminal 1: Start the Backend Brain (FastAPI)**
```bash
python -m app.main
```
Wait until you see `Uvicorn running on http://0.0.0.0:8000`.

**Terminal 2: Start the Frontend (Streamlit)**
```bash
streamlit run frontend/app.py
```
This will automatically open the UI in your browser at `http://localhost:8501`. Drag and drop your PDFs into the sidebar, click Ingest, and start chatting!

---

## 🏗️ Technical Stack

- **Orchestration:** LangGraph
- **LLM:** Google Gemini 2.5 Flash
- **Vector Database:** Qdrant (Local Disk Mode)
- **Document Processing:** PyMuPDF, SentenceTransformers (`all-MiniLM-L6-v2`)
- **Backend/Frontend:** FastAPI, Streamlit

---
*Built to help students study smarter, not harder.* 🎓

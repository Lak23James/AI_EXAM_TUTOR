import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="AI Exam Tutor", page_icon="🎓", layout="wide")

st.title("🎓 AI Exam Tutor (Agentic RAG)")
st.markdown("Your personalized, zero-hallucination university study assistant.")

# ==========================================
# SIDEBAR: Knowledge Injection
# ==========================================
with st.sidebar:
    st.header("📚 Inject Knowledge")
    st.markdown("Upload textbooks, past papers, or personal notes to the Qdrant Master Database.")
    
    uploaded_file = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"])
    source_type = st.selectbox(
        "Document Type (Assigns Metadata Filter)",
        ["master_textbook", "student_notes", "pyq"],
        format_func=lambda x: {
            "master_textbook": "Official Syllabus/Textbook", 
            "student_notes": "My Personal Notes", 
            "pyq": "Past Year Paper (PYQ)"
        }[x]
    )
    
    if st.button("Ingest Document") and uploaded_file:
        with st.spinner("Omni-parsing & embedding document..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
            data = {"source_type": source_type, "user_id": "student_123"}
            try:
                response = requests.post(f"{API_URL}/upload", files=files, data=data)
                if response.status_code == 200:
                    st.success("Successfully embedded into Master Database!")
                else:
                    st.error(f"Error: {response.text}")
            except Exception as e:
                st.error(f"Failed to connect: {str(e)}")

# ==========================================
# MAIN PAGE: Chat Interface
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        
        # Render dynamic Mermaid.js flowcharts
        if msg.get("mermaid"):
            st.markdown("### Process Flowchart")
            st.markdown(f"```mermaid\n{msg['mermaid']}\n```")
            
        # Render harsh Auditor warnings
        if msg.get("audit") and any(msg["audit"]):
            for issue in msg["audit"]:
                if issue and issue != "['No errors found.']":
                    st.error(f"⚠️ Audit Warning: {issue}")

# Input Box
if prompt := st.chat_input("Ask a question, request a flowchart, or audit your notes..."):
    # Render user query
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Call Backend Brain
    with st.chat_message("assistant"):
        with st.spinner("Thinking (Routing via LangGraph to Specialist Agent)..."):
            try:
                response = requests.post(f"{API_URL}/chat", json={"query": prompt, "user_id": "student_123"})
                if response.status_code == 200:
                    data = response.json()
                    answer = data.get("answer", "")
                    flowchart = data.get("flowchart_code", "")
                    audit = data.get("audit_report", [])
                    
                    st.markdown(answer)
                    if flowchart:
                        st.markdown("### Process Flowchart")
                        st.markdown(f"```mermaid\n{flowchart}\n```")
                    if audit and any(audit):
                        for issue in audit:
                            if issue and issue != "['No errors found.']":
                                st.error(f"⚠️ Audit Warning: {issue}")
                            
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": answer,
                        "mermaid": flowchart,
                        "audit": audit
                    })
                else:
                    st.error("Backend Error: " + response.text)
            except Exception as e:
                st.error("Failed to connect to backend API. Please start main.py first.")

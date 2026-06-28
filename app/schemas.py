# Pydantic schemas for the API requests and responses
from pydantic import BaseModel, Field
from typing import List, Optional

class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = None

class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    session_id: Optional[str] = None

class QuestionOption(BaseModel):
    key: str = Field(..., description="Option letter, e.g., A, B, C, D")
    value: str = Field(..., description="The option text")

class QuizQuestion(BaseModel):
    id: int
    question: str = Field(..., description="The question text")
    options: List[QuestionOption] = Field(..., description="List of multiple-choice options")
    correct_option: str = Field(..., description="The key of the correct option, e.g., A")
    explanation: str = Field(..., description="Explanation of why this option is correct")

class QuizGenerationRequest(BaseModel):
    num_questions: int = Field(default=5, ge=1, le=20)
    topic: Optional[str] = Field(None, description="Specific topic to focus the quiz on")

class QuizResponse(BaseModel):
    questions: List[QuizQuestion]
    topic: Optional[str] = None

class DocumentIngestResponse(BaseModel):
    filename: str
    status: str
    chunks_created: int
    message: str

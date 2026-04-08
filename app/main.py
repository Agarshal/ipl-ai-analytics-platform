"""FastAPI entrypoint for IPL AI chatbot backend."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.chatbot import IPLChatbot


app = FastAPI(
    title="IPL AI Chatbot API",
    description="FastAPI backend for IPL cricket stats and predictions chatbot.",
    version="1.0.0",
)

chatbot = IPLChatbot()


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=2, description="User question about IPL")
    session_id: str = Field(
        default="default",
        description="Client session identifier for context-aware follow-up queries.",
    )


class ChatResponse(BaseModel):
    response: str
    intent: str
    data: dict | None = None


@app.get("/")
def root() -> dict:
    return {
        "message": "IPL AI Chatbot backend is running.",
        "endpoints": {
            "chat": "POST /chat",
            "docs": "/docs",
        },
    }


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest) -> ChatResponse:
    try:
        result = chatbot.chat(payload.query, session_id=payload.session_id)
        return ChatResponse(response=result.text, intent=result.intent, data=result.data)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to process query: {exc}") from exc

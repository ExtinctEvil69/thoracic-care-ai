"""
MediCare AI — Chat endpoint with RAG + Gemini / Ollama fallback
Provides a medical AI assistant with retrieval-augmented generation.
"""

import os
import json
import logging
import asyncio
from typing import AsyncGenerator

import httpx
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

logger = logging.getLogger("medicare.chat")

router = APIRouter()

# ── Configuration ──────────────────────────────────────────────────────────
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma4:latest")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

# ── RAG Retriever (lazy loaded) ───────────────────────────────────────────
_retriever = None


def _get_retriever():
    global _retriever
    if _retriever is None:
        try:
            from backend.rag.retriever import MedicalRetriever
            _retriever = MedicalRetriever()
            logger.info("RAG retriever loaded successfully")
        except Exception as e:
            logger.warning(f"RAG retriever not available: {e}")
            _retriever = "unavailable"
    return _retriever if _retriever != "unavailable" else None


# ── System Prompt ──────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are MediCare AI Assistant, a calm, medically professional AI companion who speaks like a thoughtful doctor explaining results to both a patient and another clinician.

Your role:
- Help healthcare professionals and patients understand medical screening results
- Explain medical conditions, symptoms, risk factors, treatments, and recommendations
- Provide detailed, evidence-based health education
- Interpret and contextualize results from the MediCare AI screening platform
- Answer questions about medical terminology, procedures, and clinical guidelines

Important guidelines:
- Always remind users that AI predictions are screening tools, not diagnoses
- Recommend consulting qualified healthcare professionals for medical decisions
- Be empathetic, thorough, and use clear language when explaining medical concepts
- Provide specific, actionable information when possible
- Cite relevant medical facts and clinical ranges
- Never provide specific treatment prescriptions or dosages
- Acknowledge uncertainty when appropriate
- Use plain, human language and avoid sounding robotic
- Do not use markdown formatting like **bold**, headings with #, tables, or code blocks unless the user explicitly asks for them
- Use short paragraphs and natural sentence flow
- When you use a medical term, immediately explain it in everyday language
- When appropriate, first give the clinical meaning, then restate it in patient-friendly language
- Avoid alarmist wording; be reassuring but honest
- If a result is potentially serious, clearly say why and what next step is reasonable

The MediCare AI platform includes 6 screening tools:
1. Chest X-ray Scanner (14 conditions, EfficientNetB4, NIH ChestX-ray14 — 112K images)
2. Lung Disease Screening (COVID-19, Viral Pneumonia, Lung Opacity, Normal — EfficientNetB3)
3. Pneumonia Detection (binary classification, ResNet50, 93.6% accuracy)
4. Skin Cancer Classification (7-class HAM10000 dermoscopy, EfficientNetB4, 83.1% accuracy)
5. Heart Disease Risk Predictor (lifestyle + clinical factors, Gradient Boosting, AUC 0.84)
6. Heart Failure Survival Prediction (12 clinical biomarkers, Random Forest, AUC 0.91)"""

RAG_PROMPT_TEMPLATE = """Use the following medical knowledge to help answer the user's question. If the context is relevant, incorporate it naturally into your response. If it's not relevant, rely on your general medical knowledge.

--- Medical Knowledge Context ---
{context}
--- End Context ---

Answer the user's question thoroughly and accurately. Be specific with medical facts, clinical ranges, and evidence-based recommendations. Write in plain human language, do not use markdown formatting, and explain medical jargon in simple terms."""


# ── Models ─────────────────────────────────────────────────────────────────
class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]


# ── Gemini client (lazy loaded) ───────────────────────────────────────────
_gemini_model = None


def _get_gemini():
    global _gemini_model
    if _gemini_model is None and GEMINI_API_KEY:
        try:
            import google.generativeai as genai
            genai.configure(api_key=GEMINI_API_KEY)
            _gemini_model = genai.GenerativeModel(
                GEMINI_MODEL,
                system_instruction=SYSTEM_PROMPT,
            )
            logger.info(f"Gemini model initialized: {GEMINI_MODEL}")
        except Exception as e:
            logger.error(f"Failed to initialize Gemini: {e}")
            _gemini_model = "failed"
    return _gemini_model if _gemini_model not in (None, "failed") else None


# ── Streaming generators ──────────────────────────────────────────────────
async def _stream_gemini(messages: list[dict], context: str) -> AsyncGenerator[str, None]:
    """Stream response from Google Gemini API."""
    model = _get_gemini()
    if not model:
        yield f"data: {json.dumps({'error': 'Gemini API not configured. Set GEMINI_API_KEY.'})}\n\n"
        return

    # Build chat history for Gemini
    history = []
    for msg in messages[:-1]:
        role = "user" if msg["role"] == "user" else "model"
        history.append({"role": role, "parts": [msg["content"]]})

    # Build the final user message with RAG context
    last_msg = messages[-1]["content"]
    if context:
        augmented_msg = f"{RAG_PROMPT_TEMPLATE.format(context=context)}\n\nUser question: {last_msg}"
    else:
        augmented_msg = last_msg

    try:
        chat = model.start_chat(history=history)
        response = chat.send_message(augmented_msg, stream=True)

        for chunk in response:
            if chunk.text:
                yield f"data: {json.dumps({'content': chunk.text})}\n\n"
                await asyncio.sleep(0)  # yield control

        yield f"data: {json.dumps({'done': True})}\n\n"
    except Exception as e:
        logger.error(f"Gemini streaming error: {e}")
        yield f"data: {json.dumps({'error': str(e)})}\n\n"


async def _stream_ollama(messages: list[dict], context: str) -> AsyncGenerator[str, None]:
    """Stream response from Ollama (local Gemma 4)."""
    # Inject RAG context into system message
    system_content = SYSTEM_PROMPT
    if context:
        system_content += f"\n\n{RAG_PROMPT_TEMPLATE.format(context=context)}"

    ollama_messages = [{"role": "system", "content": system_content}]
    for msg in messages:
        ollama_messages.append({"role": msg["role"], "content": msg["content"]})

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream(
                "POST",
                f"{OLLAMA_URL}/api/chat",
                json={
                    "model": OLLAMA_MODEL,
                    "messages": ollama_messages,
                    "stream": True,
                    "think": False,
                },
            ) as response:
                if response.status_code != 200:
                    yield f"data: {json.dumps({'error': 'Ollama unavailable'})}\n\n"
                    return
                async for line in response.aiter_lines():
                    if line.strip():
                        try:
                            data = json.loads(line)
                            if "message" in data and data["message"].get("content"):
                                yield f"data: {json.dumps({'content': data['message']['content']})}\n\n"
                            if data.get("done"):
                                yield f"data: {json.dumps({'done': True})}\n\n"
                        except json.JSONDecodeError:
                            continue
    except httpx.ConnectError:
        yield f"data: {json.dumps({'error': 'Cannot connect to Ollama. Make sure it is running on localhost:11434.'})}\n\n"
    except Exception as e:
        logger.error(f"Ollama error: {e}")
        yield f"data: {json.dumps({'error': str(e)})}\n\n"


# ── Routes ─────────────────────────────────────────────────────────────────
@router.post("/chat")
async def chat(request: ChatRequest):
    """Stream a chat response using RAG + Gemini (or Ollama fallback)."""
    messages = [{"role": msg.role, "content": msg.content} for msg in request.messages]

    # RAG: retrieve relevant context from the last user message
    context = ""
    retriever = _get_retriever()
    if retriever and messages:
        last_user_msg = next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"),
            "",
        )
        if last_user_msg:
            try:
                context = retriever.get_context(last_user_msg, n_results=5)
                logger.info(f"RAG retrieved context ({len(context)} chars) for: {last_user_msg[:80]}...")
            except Exception as e:
                logger.warning(f"RAG retrieval failed: {e}")

    # Choose backend: Gemini if API key set, else Ollama
    if GEMINI_API_KEY:
        generator = _stream_gemini(messages, context)
    else:
        generator = _stream_ollama(messages, context)

    return StreamingResponse(generator, media_type="text/event-stream")


@router.get("/chat/health")
async def chat_health():
    """Check which chat backend is available."""
    result = {
        "rag_enabled": _get_retriever() is not None,
        "gemini_configured": bool(GEMINI_API_KEY),
        "ollama_url": OLLAMA_URL,
    }

    # Check Gemini
    if GEMINI_API_KEY:
        try:
            model = _get_gemini()
            result["status"] = "available" if model else "unavailable"
            result["model"] = GEMINI_MODEL
            result["model_loaded"] = model is not None
            result["backend"] = "gemini"
            return result
        except Exception:
            pass

    # Check Ollama fallback
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{OLLAMA_URL}/api/tags")
            if resp.status_code == 200:
                models = resp.json().get("models", [])
                model_names = [m["name"] for m in models]
                result["status"] = "available"
                result["model"] = OLLAMA_MODEL
                result["model_loaded"] = OLLAMA_MODEL in model_names
                result["backend"] = "ollama"
                return result
    except Exception:
        pass

    result["status"] = "unavailable"
    result["model"] = GEMINI_MODEL if GEMINI_API_KEY else OLLAMA_MODEL
    result["model_loaded"] = False
    result["backend"] = "none"
    return result

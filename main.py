import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel

from financial_calc import anonymize_text, calculate_financial_ratios
from prompts import SYSTEM_PROMPT, build_user_prompt
from rag_engine import RAGEngine

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
SESSION_STATE_PATH = UPLOAD_DIR / "session_state.json"
RAG_CACHE_PATH = UPLOAD_DIR / "rag_cache.json"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Finova AI API",
    description="Üretim ölçekli KOBİ'ler için deterministik + RAG finansal karar destek API'si",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag_engine = RAGEngine(cache_path=str(RAG_CACHE_PATH))


def _default_state() -> Dict[str, Any]:
    return {
        "financial_data": None,
        "excel_file": None,
        "pdf_file": None,
        "company_names": [],
        "indexed_chunks": rag_engine.chunk_count,
    }


def _load_session_state() -> Dict[str, Any]:
    if SESSION_STATE_PATH.exists():
        try:
            with SESSION_STATE_PATH.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                state = _default_state()
                state.update(data)
                state["indexed_chunks"] = rag_engine.chunk_count
                return state
        except Exception:
            pass
    return _default_state()


def _save_session_state(state: Dict[str, Any]) -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    with SESSION_STATE_PATH.open("w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


session_state: Dict[str, Any] = _load_session_state()


def _parse_company_names(raw: str) -> List[str]:
    return [name.strip() for name in raw.split(",") if name.strip()]


class AskRequest(BaseModel):
    question: str
    top_k: int = 8
    company_names: Optional[List[str]] = None


@app.get("/health")
def health_check() -> Dict[str, Any]:
    load_dotenv(override=True)
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    return {
        "status": "ok",
        "financial_loaded": session_state.get("financial_data") is not None,
        "excel_file": session_state.get("excel_file"),
        "pdf_file": session_state.get("pdf_file"),
        "indexed_chunks": rag_engine.chunk_count,
        "mongo_connected": rag_engine.mongo_connected,
        "mongo_error": rag_engine.mongo_error,
        "gemini_api_key_set": bool(gemini_key),
        "company_names": session_state.get("company_names", []),
    }


@app.get("/state")
def get_state() -> Dict[str, Any]:
    return {
        "financial_data": session_state.get("financial_data"),
        "excel_file": session_state.get("excel_file"),
        "pdf_file": session_state.get("pdf_file"),
        "company_names": session_state.get("company_names", []),
        "indexed_chunks": rag_engine.chunk_count,
        "mongo_connected": rag_engine.mongo_connected,
        "mongo_error": rag_engine.mongo_error,
    }


@app.post("/upload")
async def upload_documents(
    excel_file: Optional[UploadFile] = File(default=None),
    pdf_file: Optional[UploadFile] = File(default=None),
    company_names: str = Form(default=""),
) -> Dict[str, Any]:
    if excel_file is None and pdf_file is None:
        raise HTTPException(
            status_code=400,
            detail="En az bir Excel (.xls/.xlsx) veya PDF (.pdf) dosyası yüklemelisiniz.",
        )

    parsed_names = _parse_company_names(company_names)
    if parsed_names:
        session_state["company_names"] = parsed_names

    active_names = session_state.get("company_names", [])

    if excel_file is not None and excel_file.filename:
        ext = Path(excel_file.filename).suffix.lower()
        if ext not in {".xls", ".xlsx"}:
            raise HTTPException(
                status_code=400,
                detail="Finansal tablo dosyası .xls veya .xlsx uzantılı olmalıdır.",
            )
        safe_name = Path(excel_file.filename).name
        excel_path = UPLOAD_DIR / safe_name
        content = await excel_file.read()
        excel_path.write_bytes(content)

        try:
            ratios_result = calculate_financial_ratios(str(excel_path))
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Excel dosyası işlenemedi: {exc}",
            ) from exc

        session_state["financial_data"] = ratios_result
        session_state["excel_file"] = safe_name

    if pdf_file is not None and pdf_file.filename:
        ext = Path(pdf_file.filename).suffix.lower()
        if ext != ".pdf":
            raise HTTPException(
                status_code=400,
                detail="Dipnot dosyası .pdf uzantılı olmalıdır.",
            )
        safe_name = Path(pdf_file.filename).name
        pdf_path = UPLOAD_DIR / safe_name
        content = await pdf_file.read()
        pdf_path.write_bytes(content)

        try:
            chunk_count = rag_engine.index_pdf(
                str(pdf_path),
                company_names=active_names,
                source_name=safe_name,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail=f"PDF dosyası indekslenemedi: {exc}",
            ) from exc

        session_state["pdf_file"] = safe_name
        session_state["indexed_chunks"] = chunk_count

    session_state["indexed_chunks"] = rag_engine.chunk_count
    _save_session_state(session_state)

    return {
        "status": "success",
        "excel_file": session_state.get("excel_file"),
        "pdf_file": session_state.get("pdf_file"),
        "company_names": session_state.get("company_names", []),
        "indexed_chunks": rag_engine.chunk_count,
        "mongo_connected": rag_engine.mongo_connected,
        "financial_data": session_state.get("financial_data"),
    }


@app.post("/ask")
def ask_question(payload: AskRequest) -> Dict[str, Any]:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Soru boş olamaz.")

    load_dotenv(override=True)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="GEMINI_API_KEY tanımlı değil. Lütfen .env dosyasına anahtarınızı ekleyin.",
        )

    active_names = (
        payload.company_names
        if payload.company_names is not None
        else session_state.get("company_names", [])
    )
    masked_question = anonymize_text(question, company_names=active_names)

    top_k = max(1, min(payload.top_k, 12))
    sources = rag_engine.search(masked_question, top_k=top_k)

    if sources:
        rag_context = "\n\n".join(
            f"[Sayfa {src['page']}"
            + (f" | {src['note_title']}" if src.get("note_title") else "")
            + f"]\n{src['text']}"
            for src in sources
        )
    else:
        rag_context = "Yüklenmiş veya soruyla eşleşen finansal dipnot parçası bulunmuyor."

    financial_data = session_state.get("financial_data")
    if financial_data is not None:
        deterministic_json = json.dumps(financial_data, ensure_ascii=False, indent=2)
    else:
        deterministic_json = "Henüz finansal tablo (Excel) yüklenmedi."

    user_prompt = build_user_prompt(
        question=masked_question,
        deterministic_json=deterministic_json,
        rag_context=rag_context,
    )

    fallback_models = [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
        "gemini-3.5-flash-lite",
    ]
    env_model = os.getenv("GEMINI_MODEL", "").strip()
    if env_model:
        fallback_models = [env_model] + [m for m in fallback_models if m != env_model]

    client = genai.Client(api_key=api_key)
    answer_text = ""
    used_model = ""
    last_error: Optional[Exception] = None
    backoff_delays = [2, 4, 6]
    backoff_idx = 0
    saw_overload = False

    for model_name in fallback_models:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.1,
                ),
            )
            answer_text = (response.text or "").strip()
            used_model = model_name
            break
        except Exception as exc:
            last_error = exc
            err_str = str(exc)
            if (
                "503" in err_str
                or "429" in err_str
                or "UNAVAILABLE" in err_str
                or "RESOURCE_EXHAUSTED" in err_str
            ):
                saw_overload = True
                if backoff_idx < len(backoff_delays):
                    time.sleep(backoff_delays[backoff_idx])
                    backoff_idx += 1
                continue
            if "404" in err_str or "NOT_FOUND" in err_str:
                continue
            raise HTTPException(
                status_code=502,
                detail=f"Gemini API hatası ({model_name}): {exc}",
            ) from exc

    # Tum modeller 503/429 verdiyse son bir kez en guncel modelle tekrar dene
    if not used_model and saw_overload and fallback_models:
        if backoff_idx < len(backoff_delays):
            time.sleep(backoff_delays[backoff_idx])
        final_model = fallback_models[-1]
        try:
            response = client.models.generate_content(
                model=final_model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.1,
                ),
            )
            answer_text = (response.text or "").strip()
            used_model = final_model
        except Exception as exc:
            last_error = exc

    if not used_model:
        if saw_overload:
            raise HTTPException(
                status_code=503,
                detail="Google Gemini sunucuları şu an geçici olarak yoğun (503). Lütfen 10 saniye bekleyip soruyu tekrar gönderin.",
            )
        raise HTTPException(
            status_code=502,
            detail=f"Gemini API hatası (tüm yedek modeller denendi): {last_error}",
        )

    if not answer_text:
        answer_text = "Modelden boş yanıt döndü."

    return {
        "answer": answer_text,
        "masked_question": masked_question,
        "model": used_model,
        "sources": sources,
    }


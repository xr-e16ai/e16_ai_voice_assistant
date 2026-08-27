import os
import logging
import time
import json
import re
import datetime
from dotenv import load_dotenv

from google.oauth2 import service_account
from googleapiclient.discovery import build

# 1. LOAD DOTENV FIRST
load_dotenv()

# 2. VECTOR STORE CHECK & AUTO-INGEST
db_path = os.path.join(os.path.dirname(__file__), "vector_store")
if not os.path.exists(db_path) or not os.listdir(db_path):
    print("🚀 Vector store not found — ingesting...")
    try:
        from src.ingest import ingest_documents
        ingest_documents()
    except Exception as e:
        print(f"❌ CRITICAL ERROR: Ingestion failed: {e}")
        os._exit(1)
else:
    print("✅ Vector store detected.")

# 3. LOCAL IMPORTS
from src.embeddings import get_vector_store
from src.response_router import get_response, session_store, MANDATORY_WELCOME_PITCH

# 4. FASTAPI SETUP
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("E16_API")

app = FastAPI(title="E16 AI - Assistant Voice Gateway")

# Deduplication: track last processed (normalized_message, timestamp) per call_id.
# Retell's ASR can fire multiple response_required events for the same utterance as it
# refines the transcription — this prevents each refinement from triggering a full LLM turn.
_last_processed: dict = {}  # call_id → (normalized_msg, timestamp)
_intro_update_only_fired: set = set()  # call_ids that already got a response via update_only during INTRO TTS

def _normalize_for_dedup(text: str) -> str:
    normalized = re.sub(r'\b([a-zA-Z])( [a-zA-Z])+\b', lambda m: m.group(0).replace(' ', ''), text)
    normalized = re.sub(r'[.!?,;]+$', '', normalized)  # "Hello." and "Hello?" are the same utterance
    normalized = re.sub(r'^(uh+|um+|ah+|oh+|er+|hmm*|mm+)[,\s]+', '', normalized, flags=re.IGNORECASE)
    return normalized.lower().strip()

# Global Vector Store
vector_store = get_vector_store()
logger.info("✅ Vector store connected")
print("✅ Ready.")

class ChatRequest(BaseModel):
    message: str
    session_id: str = "default_session"

# Retell Webhook Endpoint for Google Sheets
@app.post("/call-complete")
async def call_complete(payload: dict):
    logger.info("Received post-call webhook from Retell")
    
    # 1. Verify event type
    event = payload.get("event")
    if event != "call_analyzed":
        return {"status": "ignored", "reason": "Not a call_analyzed event"}
        
    call_data = payload.get("call", {})
    
    # 2. Extract Fields
    call_id = call_data.get("call_id", "Unknown")
    phone_number = call_data.get("from_number") or call_data.get("to_number", "Unknown")
    
    analysis = call_data.get("call_analysis", {})
    sentiment = analysis.get("user_sentiment", "Neutral")
    summary = analysis.get("call_summary", "")
    
    # 3. Status and Slots Logic (Checking session store for captured details / scheduling state)
    session = session_store.get(call_id)
    slots = session.get("slots", {})
    has_slots = any(slots.values()) if slots else False
    state = session.get("state", "INTRO")
    
    # A lead is interested if sentiment is positive OR if slots/scheduling was initiated
    is_interested = (sentiment.lower() == "positive" or state in ["MEETING_SCHEDULING", "MEETING_BOOKED"] or has_slots)
    status = "Interested - Follow Up" if is_interested else "Not Interested"
    
    # 4. Date & Time
    timestamp_ms = call_data.get("start_timestamp")
    if timestamp_ms:
        dt = datetime.datetime.fromtimestamp(timestamp_ms / 1000.0)
    else:
        dt = datetime.datetime.now()
        
    date_str = dt.strftime("%Y-%m-%d")
    time_str = dt.strftime("%H:%M:%S")
    
    # 5. Extract Slots if Lead is Positive
    lead_details = ""
    if is_interested:
        details_list = []
        if slots:
            for key, val in slots.items():
                if val:
                    details_list.append(f"{key.capitalize()}: {val}")
        lead_details = ", ".join(details_list) if details_list else "No details captured"
    else:
        lead_details = "N/A"

    # 6. Write to Google Sheets
    try:
        logger.info(f"Available env vars on Railway: {list(os.environ.keys())}")
        credentials_json = os.environ.get("GOOGLE_CREDENTIALS_JSON")
        sheet_id = os.environ.get("GOOGLE_SHEET_ID")
        
        if not credentials_json or not sheet_id:
            missing = []
            if not credentials_json: missing.append("GOOGLE_CREDENTIALS_JSON")
            if not sheet_id: missing.append("GOOGLE_SHEET_ID")
            logger.error(f"Missing environment variables: {', '.join(missing)}")
            return {"status": "error", "message": f"Missing credentials configuration: {', '.join(missing)}"}
            
        creds_dict = json.loads(credentials_json)
        creds = service_account.Credentials.from_service_account_info(
            creds_dict, scopes=["https://www.googleapis.com/auth/spreadsheets"]
        )
        
        service = build("sheets", "v4", credentials=creds)
        
        row_data = [[date_str, time_str, phone_number, summary, sentiment, status, call_id, lead_details]]
        
        body = {"values": row_data}
        result = service.spreadsheets().values().append(
            spreadsheetId=sheet_id,
            range="Sheet1!A:H", # Adjust if your sheet name is different
            valueInputOption="USER_ENTERED",
            insertDataOption="INSERT_ROWS",
            body=body
        ).execute()
        
        logger.info(f"Successfully appended row to Google Sheet. Updates: {result.get('updates')}")
        return {"status": "ok"}
        
    except Exception as e:
        logger.error(f"Failed to write to Google Sheets: {e}")
        return {"status": "error", "message": str(e)}

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "vector_store": "loaded",
        "websocket_path": "/llm-websocket/{call_id}",
        "protocol": "retell-custom-llm"
    }

@app.post("/seed_batch")
async def seed_batch(file: UploadFile = File(...)):
    """Accept an Excel upload and pre-seed all leads by phone number."""
    import io
    import pandas as pd
    contents = await file.read()
    try:
        if file.filename and file.filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(contents))
        else:
            df = pd.read_excel(io.BytesIO(contents))
    except Exception as e:
        return {"status": "error", "message": f"Could not parse file: {e}"}
    seeded = []
    for _, row in df.iterrows():
        phone = str(row.get("phone number", "")).strip()
        # pandas reads numeric columns as floats — "916383869962.0" → "916383869962"
        if phone.endswith(".0"):
            phone = phone[:-2]
        # ensure + prefix
        if phone and not phone.startswith("+"):
            phone = "+" + phone
        if not phone or phone in ("nan", "+nan", "+"):
            continue
        session = session_store.get(phone)
        session["lead"] = {
            "name":     str(row.get("Person name", "")).strip(),
            "company":  str(row.get("Company Name", "")).strip(),
            "industry": str(row.get("Industry", "")).strip(),
            "phone":    phone
        }
        session_store.save(phone, session)
        seeded.append({
            "phone":    phone,
            "name":     session["lead"]["name"],
            "company":  session["lead"]["company"],
            "industry": session["lead"]["industry"]
        })
    logger.info(f"📊 Batch seeded {len(seeded)} leads")
    return {"status": "ok", "seeded": len(seeded), "leads": seeded}


async def _dial_queue(payloads: list, retell_api_key: str):
    """Background queue: fires one call every 3 minutes."""
    import httpx
    import asyncio
    async with httpx.AsyncClient(timeout=30) as client:
        for item in payloads:
            try:
                resp = await client.post(
                    "https://api.retellai.com/v2/create-phone-call",
                    headers={"Authorization": f"Bearer {retell_api_key}"},
                    json=item["payload"]
                )
                logger.info(f"📞 Dialed | phone={item['phone']} | status={resp.status_code}")
            except Exception as e:
                logger.error(f"❌ Dial failed | phone={item['phone']} | error={e}")
            await asyncio.sleep(180)  # 3 min between calls


@app.post("/make_calls")
async def make_calls(file: UploadFile = File(...)):
    """Upload Excel → returns instantly, dials in background every 3 mins."""
    import io
    import pandas as pd
    import asyncio

    retell_api_key  = os.environ.get("RETELL_API_KEY", "")
    from_number     = os.environ.get("RETELL_FROM_NUMBER", "")
    agent_id        = os.environ.get("RETELL_AGENT_ID", "")

    if not retell_api_key or not from_number or not agent_id:
        return {"status": "error", "message": "RETELL_API_KEY / RETELL_FROM_NUMBER / RETELL_AGENT_ID not set in env"}

    contents = await file.read()
    try:
        if file.filename and file.filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(contents))
        else:
            df = pd.read_excel(io.BytesIO(contents))
    except Exception as e:
        return {"status": "error", "message": f"Could not parse file: {e}"}

    payloads = []
    for _, row in df.iterrows():
        phone = str(row.get("phone number", "")).strip()
        if phone.endswith(".0"):
            phone = phone[:-2]
        if phone:
            if phone.startswith("+91"):
                pass
            elif phone.startswith("91") and len(phone) == 12:
                phone = "+" + phone
            elif phone.startswith("+"):
                phone = "+91" + phone[1:]
            else:
                phone = "+91" + phone
        if not phone or phone in ("nan", "+nan", "+"):
            continue

        metadata = {
            "Person name":  str(row.get("Person name", "")).strip(),
            "Company Name": str(row.get("Company Name", "")).strip(),
            "Industry":     str(row.get("Industry", "")).strip(),
        }
        payloads.append({
            "phone": phone,
            "payload": {
                "from_number": from_number,
                "to_number":   phone,
                "agent_id":    agent_id,
                "metadata":    metadata,
                "retell_llm_dynamic_variables": metadata,
            }
        })

    # Return immediately — fire background queue
    asyncio.create_task(_dial_queue(payloads, retell_api_key))
    logger.info(f"📋 Queued {len(payloads)} calls — dialing every 3 mins in background")
    return {"status": "ok", "calls_queued": len(payloads), "estimated_duration_mins": len(payloads) * 3}


@app.post("/init_session")
async def init_session(data: dict):
    session_id = data.get("session_id")
    if not session_id:
        return {"status": "error", "message": "session_id required"}
    session = session_store.get(session_id)
    session["lead"] = {
        "name": data.get("name", ""),
        "company": data.get("company", ""),
        "industry": data.get("industry", ""),
        "phone": data.get("phone", "")
    }
    session_store.save(session_id, session)
    return {"status": "ok", "session_id": session_id}

@app.post("/chat")
async def chat(request: ChatRequest):
    start_time = time.perf_counter()
    try:
        res = get_response(request.message, request.session_id, vector_store)
        latency = round(time.perf_counter() - start_time, 3)
        return {
            "response": res["response"],
            "tier": res["tier"],
            "latency_seconds": latency,
            "status": "success"
        }
    except Exception as e:
        logger.error(f"Error in /chat: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal Server Error")

@app.post("/debug/chroma")
async def debug_chroma(request: ChatRequest):
    try:
        results = vector_store.similarity_search_with_score(request.message, k=3)
        return {
            "query": request.message,
            "results": [
                {
                    "distance": float(score),
                    "content_length": len(doc.page_content),
                    "content_preview": doc.page_content[:100],
                    "source": doc.metadata.get("source", "unknown")
                }
                for doc, score in results
            ]
        }
    except Exception as e:
        logger.error(f"Debug error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# 5a. OPENAI-COMPATIBLE CUSTOM LLM ENDPOINT (For Retell & generic integrations)
@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    try:
        data = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    # Extract messages in OpenAI format
    messages = data.get("messages", [])
    if not messages:
        raise HTTPException(status_code=400, detail="Missing messages field")

    # Get the last user message
    last_message = next(
        (m["content"] for m in reversed(messages) 
         if m["role"] == "user"), ""
    )

    # Use 'user' field or standard header or default as the session ID
    session_id = data.get("user") or request.headers.get("x-retell-call-id") or "openai_session"
    
    logger.info(f"🔑 OpenAI-compatible completions request | session={session_id} | msg={last_message[:60]}")

    # Seed history from previous messages if any (to maintain continuity)
    session = session_store.get(session_id)
    if messages and not session["history"]:
        session["history"] = [
            {"role": m["role"], "content": m["content"]}
            for m in messages[:-1]
            if m.get("content")
        ]
        logger.info(f"🧠 Seeded memory from request history with {len(session['history'])} turns")

    # Get response from the router
    res = get_response(last_message, session_id, vector_store)
    response_text = res["response"]

    # Check if streaming is requested
    stream = data.get("stream", False)
    
    if stream:
        async def event_generator():
            # Send the text chunk
            chunk = {
                "id": f"chatcmpl-{session_id}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": "e16-custom-llm",
                "choices": [{
                    "index": 0,
                    "delta": {"content": response_text},
                    "finish_reason": None
                }]
            }
            yield f"data: {json.dumps(chunk)}\n\n"
            
            # Send the stop chunk
            stop_chunk = {
                "id": f"chatcmpl-{session_id}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": "e16-custom-llm",
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop"
                }]
            }
            yield f"data: {json.dumps(stop_chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")
    
    else:
        # Standard non-streaming response format
        return {
            "id": f"chatcmpl-{session_id}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "e16-custom-llm",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": response_text
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0
            }
        }

# 5. RETELL CUSTOM LLM WEBSOCKET
@app.websocket("/llm-websocket/{call_id}")
async def websocket_endpoint(websocket: WebSocket, call_id: str):
    await websocket.accept()
    logger.info(f"☎️ Retell WebSocket connected: {call_id}")

    # Send welcome immediately on connection — no dependency on call_details firing.
    # This guarantees the user hears something before saying hello, AND that the two
    # mandatory product pitches (baked into MANDATORY_WELCOME_PITCH) are delivered
    # unconditionally, before any LLM call or multi-turn state transition can fail to
    # reach them.
    welcome_msg = {
        "response_type": "response",
        "response_id": 0,
        "content": MANDATORY_WELCOME_PITCH,
        "content_complete": True,
        "end_call": False
    }
    await websocket.send_text(json.dumps(welcome_msg))
    # Seed history with the welcome so GREETING-in-INTRO re-asks the correct question
    session = session_store.get(call_id)
    session["history"].append({"role": "agent", "content": welcome_msg["content"]})
    # Ground-truth the delivery flags now — the pitch has actually been spoken,
    # verbatim, deterministically. Do not wait for downstream state/LLM logic to
    # (possibly never) mark this.
    session["company_pitch_delivered"] = True
    session["pitch_delivered"] = True

    # Fetch call metadata from Retell REST API — only source of phone/lead data
    # since Custom LLM WebSocket events never include call object or metadata.
    try:
        import httpx as _httpx
        retell_key = os.environ.get("RETELL_API_KEY", "")
        if retell_key:
            async with _httpx.AsyncClient(timeout=5) as _client:
                _resp = await _client.get(
                    f"https://api.retellai.com/v2/get-call/{call_id}",
                    headers={"Authorization": f"Bearer {retell_key}"}
                )
                if _resp.status_code == 200:
                    _call_data = _resp.json()
                    _meta = _call_data.get("metadata") or _call_data.get("retell_llm_dynamic_variables") or {}
                    _phone = _call_data.get("to_number", "")
                    if not _meta and _phone:
                        # Try phone-based seed lookup
                        for _p in [_phone, _phone.lstrip("+"), "+" + _phone.lstrip("+")]:
                            _ls = session_store.data.get(_p)
                            if _ls and _ls.get("lead"):
                                _meta = _ls["lead"]
                                break
                    if _meta:
                        session["lead"]["name"]     = _meta.get("Person name") or _meta.get("name", "")
                        session["lead"]["company"]  = _meta.get("Company Name") or _meta.get("company", "")
                        session["lead"]["industry"] = _meta.get("Industry") or _meta.get("industry", "") or "Engineering"
                        logger.info(f"📋 Lead loaded via Retell API | industry={session['lead']['industry']} | phone={_phone}")
                    else:
                        logger.info(f"⚠️ No metadata in Retell call — defaulting industry to Engineering | call_id={call_id}")
                        session["lead"]["industry"] = "Engineering"
    except Exception as _e:
        logger.error(f"❌ Retell API call fetch failed: {_e}")

    session_store.save(call_id, session)
    logger.info("👋 Welcome sent on connection")

    try:
        while True:
            message = await websocket.receive_text()
            try:
                data = json.loads(message)
            except json.JSONDecodeError:
                logger.error("❌ Malformed JSON from Retell")
                continue

            interaction_type = data.get("interaction_type")
            logger.info(f"📩 Interaction: {interaction_type}")

            if interaction_type == "call_details":
                logger.info(f"🆔 Call details received for: {call_id}")

                # Retell passes Excel contact list variables in call_details.
                # Log full payload so we can confirm the exact field path used.
                call_obj = data.get("call") or {}
                logger.info(f"📦 call_details keys={list(data.keys())} | call_keys={list(call_obj.keys())}")

                # Retell batch calling may place contact list variables at any of these paths.
                # data["retell_llm_dynamic_variables"] is the documented top-level path for custom LLM.
                metadata = (
                    data.get("retell_llm_dynamic_variables")
                    or data.get("metadata")
                    or call_obj.get("retell_llm_dynamic_variables")
                    or call_obj.get("metadata")
                    or {}
                )
                logger.info(f"📦 metadata={metadata}")

                if metadata:
                    session = session_store.get(call_id)
                    session["lead"]["name"]     = metadata.get("Person name", "")
                    session["lead"]["company"]  = metadata.get("Company Name", "")
                    session["lead"]["industry"] = metadata.get("Industry", "")
                    session["lead"]["phone"]    = metadata.get("phone number", "") or data.get("to_number", "")
                    session_store.save(call_id, session)
                    logger.info(f"📋 Lead loaded: name={session['lead']['name']} | company={session['lead']['company']} | industry={session['lead']['industry']}")

                # NOTE: the welcome (with the mandatory pitch) is NOT re-sent here.
                # It was already sent unconditionally right after websocket.accept(),
                # before this loop started listening for call_details — so a second
                # send here would always be a duplicate, never a fallback. Sending it
                # twice with the same response_id=0 caused the prospect to hear the
                # welcome pitch spoken back-to-back on every call where call_details
                # fires (the common case). See the on-connect welcome above.

            elif interaction_type == "response_required":
                transcript = data.get("transcript", [])
                response_id = data.get("response_id")

                if not transcript:
                    continue

                # Log session lead on first response_required to confirm metadata was loaded.
                # This log always survives Cloud Run's early-call log gap.
                _sess_check = session_store.get(call_id)
                if not _sess_check.get("history"):
                    logger.info(f"🎯 FIRST_RR | lead={_sess_check.get('lead', {})}")
                
                # SEED SESSION HISTORY FROM TRANSCRIPT
                session = session_store.get(call_id)
                if not session["history"]:
                    session["history"] = [
                        {"role": entry["role"], "content": entry["content"]}
                        for entry in transcript[:-1] # all but the last one (which we process below)
                        if entry.get("content")
                    ]
                    logger.info(f"🧠 Seeded memory with {len(session['history'])} past exchanges")

                # Get current message
                last_user_message = transcript[-1].get("content", "").strip()
                if not last_user_message:
                    continue

                _norm = _normalize_for_dedup(last_user_message)

                # Dedup: skip if this is the same utterance we just processed (ASR refinements)
                # With interruption sensitivity < 1, Retell discards update_only responses and
                # fires response_required after TTS ends — so we must NOT block it here.
                _prev = _last_processed.get(call_id)
                if _prev and _prev[0] == _norm and (time.time() - _prev[1]) < 3.0:
                    logger.info(f"🔄 Duplicate suppressed ({call_id}): '{last_user_message[:50]}'")
                    continue
                _last_processed[call_id] = (_norm, time.time())

                logger.info(f"🗣️ User said: {last_user_message}")
                
                res = get_response(last_user_message, call_id, vector_store)
                
                session = session_store.get(call_id)
                is_closed = session.get("state") == "CLOSED" or res.get("end_call", False)

                response_msg = {
                    "response_type": "response",
                    "response_id": response_id,
                    "content": res["response"],
                    "content_complete": True,
                    "end_call": is_closed
                }
                
                await websocket.send_text(json.dumps(response_msg))
                logger.info(f"📤 Tier {res['tier']} response sent")

            elif interaction_type == "update_only":
                # State check first — keeps future non-INTRO interruption support open.
                # The fired flag is scoped to INTRO only; it never blocks post-INTRO events.
                session = session_store.get(call_id)
                if session.get("state") != "INTRO":
                    logger.info(f"INTRO_UPDATE_ONLY_SKIPPED_NON_INTRO | state={session.get('state')}")
                    continue

                if call_id in _intro_update_only_fired:
                    logger.info("INTRO_UPDATE_ONLY_SKIPPED_ALREADY_FIRED")
                    continue

                transcript = data.get("transcript", [])
                if not transcript:
                    continue

                last_entry = transcript[-1]
                if last_entry.get("role") != "user":
                    continue

                last_user_message = last_entry.get("content", "").strip()
                if not last_user_message:
                    continue

                _intro_update_only_fired.add(call_id)
                # Do NOT set _last_processed here — response_required fires right after
                # and the 3s dedup would block it. With low interruption sensitivity,
                # Retell discards the update_only response and fires response_required
                # as the real delivery path. Let response_required handle the response.

                logger.info(f"INTRO_UPDATE_ONLY_HANDLED | msg='{last_user_message}'")
                logger.info(f"🗣️ User said (during TTS, update_only): {last_user_message}")

                res = get_response(last_user_message, call_id, vector_store)

                session = session_store.get(call_id)
                is_closed = session.get("state") == "CLOSED"

                response_msg = {
                    "response_type": "response",
                    "response_id": data.get("response_id", 1),
                    "content": res["response"],
                    "content_complete": True,
                    "end_call": is_closed
                }
                await websocket.send_text(json.dumps(response_msg))
                logger.info(f"📤 Tier {res['tier']} response sent (via update_only in INTRO)")

            elif interaction_type == "reminder_required":
                session = session_store.get(call_id)
                silence_count = session.get("silence_count", 0) + 1
                session["silence_count"] = silence_count
                session_store.save(call_id, session)
                if silence_count >= 2:
                    logger.info(f"🔇 Silence count={silence_count} → disconnecting call")
                    silence_msg = {"response_type": "response", "response_id": 0,
                                   "content": "Have a great day!", "content_complete": True, "end_call": True}
                else:
                    logger.info(f"🔇 Silence count={silence_count} → email ask")
                    silence_msg = {"response_type": "response", "response_id": 0,
                                   "content": "I'm sorry — I'm just an AI assistant. I will arrange our sales team to contact you for a meeting. May I have your email ID?",
                                   "content_complete": True, "end_call": False}
                await websocket.send_text(json.dumps(silence_msg))

            elif interaction_type == "ping":
                await websocket.send_text(json.dumps({"response_type": "pong"}))

    except WebSocketDisconnect:
        logger.info(f"🔌 Disconnected: {call_id}")
    except Exception as e:
        logger.error(f"❌ WebSocket error: {str(e)}")
    finally:
        _intro_update_only_fired.discard(call_id)
        _last_processed.pop(call_id, None)
        logger.info(f"🏁 Session closed: {call_id}")

if __name__ == '__main__':
    import uvicorn
    port = int(os.environ.get("PORT", 5000))
    uvicorn.run(app, host='0.0.0.0', port=port, reload=False)
# E16 AI — Voice Agent System Documentation

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                              RETELL AI PLATFORM                              │
│   Phone Call ──► Retell STS ──► WebSocket (Custom LLM) ──► TTS ──► Caller  │
└────────────────────────────┬─────────────────────────────────────────────────┘
                             │ WebSocket /llm-websocket/{call_id}
                             │ Events: call_details / response_required /
                             │         update_only / ping
                             ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                          FASTAPI GATEWAY  (app.py)                           │
│                          Deployed on Railway                                 │
│                                                                              │
│  ┌─────────────────┐   ┌──────────────────────┐   ┌──────────────────────┐ │
│  │  call_details   │   │  response_required    │   │     update_only      │ │
│  │  ─────────────  │   │  ──────────────────── │   │  ────────────────── │ │
│  │  Send welcome   │   │  Dedup check          │   │  INTRO state only   │ │
│  │  message (TTS)  │   │  → get_response()     │   │  One response/call  │ │
│  └─────────────────┘   └──────────────────────┘   │  via _update_only_  │ │
│                                                     │  fired flag         │ │
│                                                     └──────────────────────┘ │
│                                                                              │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │  POST /call-complete  (Retell post-call webhook)                      │   │
│  │  ─────────────────────────────────────────────                        │   │
│  │  Extract: phone, sentiment, summary, slots, state                     │   │
│  │  → Write row to Google Sheets                                         │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
└──────────────────────────────┬───────────────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                       RESPONSE ROUTER  (response_router.py)                  │
│                                                                              │
│   get_response()                                                             │
│   └─► get_global_intent()   ◄── Deterministic regex (fast, no API)         │
│       │                         + Semantic fallback (Gemini embeddings)      │
│       └─► _get_response_inner()                                              │
│           ├─ Tier 1: Canned / template  (< 50 ms, no LLM)                  │
│           ├─ Tier 2: RAG retrieval      (ChromaDB + Gemini embed)            │
│           └─ Tier 3: Full LLM           (Groq — gpt-oss-20b)              │
└──────────────────────────────┬───────────────────────────────────────────────┘
                               │
          ┌────────────────────┼────────────────────┐
          ▼                    ▼                    ▼
┌──────────────────┐  ┌─────────────────┐  ┌──────────────────────┐
│   ChromaDB       │  │  Groq API       │  │  Google Gemini API   │
│  (vector_store/) │  │  gpt-oss-20b   │  │  gemini-embedding-2  │
│  Knowledge base  │  │  Instant        │  │  Intent vectors      │
│  chunks (300 tok)│  │  < 1s latency   │  │  + RAG queries       │
└──────────────────┘  └─────────────────┘  └──────────────────────┘
```

---

## State Machine

The conversation advances through 8 states. Each state controls which intent paths and response templates are active.

```
              ┌──────────────────────────────────────────────────────┐
              │                     CALL START                        │
              └──────────────────────┬───────────────────────────────┘
                                     │ call_details event
                                     ▼
                              ┌─────────────┐
                              │    INTRO    │  ◄── Welcome TTS plays
                              └──────┬──────┘     "Am I speaking with the right job role like human resource, safety personnel"
                                     │ interest_confirmed
                                     ▼
                         ┌───────────────────────┐
                         │  INDUSTRY_COLLECTION  │  ◄── "What industry are you in?"
                         └───────────┬───────────┘
                                     │ industry_provided
                                     ▼
                           ┌─────────────────────┐
                           │   INDUSTRY_PITCH    │  ◄── Industry-specific XR pitch
                           └─────────┬───────────┘
                                     │ positive_response
                                     ▼
                              ┌─────────────┐
                              │  DISCOVERY  │  ◄── 3–5 qualification questions
                              └──────┬──────┘     qual_score tracked
                                     │ qualified_lead (score ≥ 2)
                                     ▼
                             ┌───────────────┐
                             │  MEETING_ASK  │  ◄── "Would a 15-min demo make sense?"
                             └──────┬────────┘
                                    │ meeting_accepted
                                    ▼
                        ┌──────────────────────┐
                        │  MEETING_SCHEDULING  │  ◄── Collect format / time / email
                        └──────────┬───────────┘
                                   │ meeting_details_collected
                                   ▼
                          ┌─────────────────────┐
                          │   MEETING_BOOKED    │  ◄── Confirm & close
                          └──────────┬──────────┘
                                     │
                                     ▼
                               ┌──────────┐
                               │  CLOSED  │  ◄── end_call = true
                               └──────────┘

  ─ ─ ─ Any state ─ ─ ─► CLOSED  on REJECTION intent
  ─ ─ ─ Any state ─ ─ ─► CLOSED  on MEETING_DECLINED
```

### State Transition Rules

| From State          | Event                    | To State             |
|---------------------|--------------------------|----------------------|
| INTRO               | interest_confirmed       | INDUSTRY_COLLECTION  |
| INDUSTRY_COLLECTION | industry_provided        | INDUSTRY_PITCH       |
| INDUSTRY_PITCH      | positive_response        | DISCOVERY            |
| DISCOVERY           | qualified_lead           | MEETING_ASK          |
| MEETING_ASK         | meeting_accepted         | MEETING_SCHEDULING   |
| MEETING_SCHEDULING  | meeting_details_collected| MEETING_BOOKED       |
| Any                 | rejection                | CLOSED               |

---

## Intent Classification

Every user message goes through a two-layer pipeline inside `get_global_intent()`.

### Layer 1 — Deterministic (regex, ~0 ms)

Checked in priority order:

| Priority | Intent           | Trigger                                              |
|----------|------------------|------------------------------------------------------|
| 0        | CHECK_PRESENCE   | "hello? hello?", "are you there", "can you hear me" |
| 1        | REJECTION        | "not interested", "wrong number", "do not call"      |
| 1b       | MEETING_DECLINED | Bare "no" when last bot turn had a meeting question  |
| 2        | MEETING_REQUEST  | "book a call", "schedule a demo", "does Tuesday work"|
| 3        | GREETING         | "hi / hello / hey" at turn start                     |
| 4        | DISCOVERY_RESPONSE| Qualification signal patterns                       |
| 5        | FOLLOW_UP        | "that", "it", "tell me more", "go on"               |

### Layer 2 — Semantic (Gemini embedding cosine similarity)

Fires only when Layer 1 returns `OTHER` and the message is ≥ 6 words.

```
message → Gemini embed_query() → cosine similarity against cached intent vectors
         ↓
  schedule_meeting | discovery | question | goodbye | meeting_accepted
         ↓
  threshold: highest cosine score wins
```

Intent vectors are pre-computed at startup and cached to `intent_cache.pkl`.

### Short-Message Guard

Messages with fewer than 6 words (`_short_message = True`) skip both semantic sections in `get_global_intent`. This prevents expensive embedding calls for "Yes", "No", "Hello", etc.

---

## Response Tier System

```
User message
     │
     ▼
get_global_intent()
     │
     ├─► REJECTION / MEETING_DECLINED / CHECK_PRESENCE / GREETING-in-INTRO
     │        └─► TIER 1  (canned template, < 50 ms)
     │
     ├─► CONTEXT_UPDATE (industry keyword detected in short message)
     │        └─► TIER 1  (acknowledge + re-ask last question)
     │
     ├─► MEETING_REQUEST / MEETING_SCHEDULING slots
     │        └─► TIER 1  (scheduling templates)
     │
     ├─► QUESTION / OBJECTION / FOLLOW_UP with context available
     │        └─► TIER 2  (ChromaDB RAG → top-3 chunks → prompt)
     │
     └─► DISCOVERY / OTHER / complex multi-turn
              └─► TIER 3  (full Groq gpt-oss-20b call, ~1–2 s)
```

| Tier | Description          | Latency  | LLM Call |
|------|----------------------|----------|----------|
| 1    | Canned / template    | < 50 ms  | No       |
| 2    | RAG-grounded answer  | ~500 ms  | Yes (short prompt) |
| 3    | Full conversational  | ~1–2 s   | Yes (full context) |

---

## WebSocket Event Handling (app.py)

```
Retell WebSocket
     │
     ├── call_details ────────────────► Send welcome message
     │                                   "Hi! This is AI Assistant from E16 AI company..."
     │
     ├── response_required ───────────► Dedup check
     │                                     │
     │                                     ├─ _update_only_fired AND same msg?
     │                                     │   └─► Skip (already handled in TTS)
     │                                     │
     │                                     ├─ Same msg within 3s?
     │                                     │   └─► Skip (ASR refinement dedup)
     │                                     │
     │                                     └─► get_response() → send reply
     │
     ├── update_only ────────────────► INTRO state only
     │                                     │
     │                                     ├─ call_id in _update_only_fired?
     │                                     │   └─► Skip immediately
     │                                     │
     │                                     ├─ Empty transcript? → Skip
     │                                     ├─ Not user turn? → Skip
     │                                     │
     │                                     └─► Mark fired + get_response() → send reply
     │                                         (AT MOST ONCE per call)
     │
     └── ping ─────────────────────► Send pong
```

### Deduplication Logic

```python
_last_processed   # dict: call_id → (normalized_msg, timestamp)
_update_only_fired  # set: call_ids that already got update_only response
```

Normalization strips:
- Spaced ASR acronyms: "p p e" → "ppe"
- Trailing punctuation: "Hello?" and "Hello." → same key "hello"

---

## Knowledge Base & RAG Pipeline

```
knowledge_base/
├── *.txt   (company info, use cases, FAQs)
├── *.docx  (pitch decks, case studies)
└── *.pdf   (brochures)
        │
        ▼
ingest.py
  ├── Load all docs (TextLoader / Docx2txtLoader / PyPDFDirectoryLoader)
  ├── Split: chunk_size=300, overlap=30
  ├── Embed: Gemini gemini-embedding-2 (batches of 20, 15s delay)
  └── Store: ChromaDB → vector_store/
        │
        ▼
vector_store/  (persisted ChromaDB)
        │
        ▼  (at query time)
similarity_search_with_score(query, k=3)
        │
        ▼
Top-3 chunks → injected into Tier 2/3 prompt
```

---

## Post-Call Webhook → Google Sheets

Retell fires `POST /call-complete` with event type `call_analyzed` after every call ends and AI analysis is ready.

### Data Flow

```
Retell Platform
    │
    │  POST /call-complete
    │  {
    │    "event": "call_analyzed",
    │    "call": {
    │      "call_id": "...",
    │      "from_number": "+91...",
    │      "start_timestamp": 1234567890000,
    │      "call_analysis": {
    │        "user_sentiment": "Positive",
    │        "call_summary": "..."
    │      }
    │    }
    │  }
    │
    ▼
app.py  /call-complete handler
    │
    ├── Extract: call_id, phone, sentiment, summary, timestamp
    ├── Load session from SessionStore (slots, state, qualification_signals)
    ├── Determine status:
    │     is_interested = sentiment == "Positive"
    │                  OR state in [MEETING_SCHEDULING, MEETING_BOOKED]
    │                  OR any slots filled
    │     status = "Interested - Follow Up" | "Not Interested"
    ├── Format lead_details from slots:
    │     email, meeting_format, contact_name
    │
    ▼
Google Sheets API (service account auth)
    │
    └── Append row to Sheet1!A:H
```

### Google Sheet Column Layout

| Col | Field         | Example                              |
|-----|---------------|--------------------------------------|
| A   | Date          | 2026-06-19                           |
| B   | Time          | 14:32:07                             |
| C   | Phone Number  | +919876543210                        |
| D   | Call Summary  | "Prospect works in manufacturing..." |
| E   | Sentiment     | Positive / Neutral / Negative        |
| F   | Status        | Interested - Follow Up / Not Interested |
| G   | Call ID       | call_488f37536636f71b02e88a050a4      |
| H   | Lead Details  | Email: raj@company.com, Format: Online |

### Required Environment Variables

| Variable                 | Purpose                               |
|--------------------------|---------------------------------------|
| `GOOGLE_CREDENTIALS_JSON`| Service account JSON (stringified)    |
| `GOOGLE_SHEET_ID`        | Spreadsheet ID from the Sheets URL    |
| `GROQ_API_KEY`           | Groq gpt-oss inference                |
| `GOOGLE_API_KEY`         | Gemini embeddings                     |

### Webhook Configuration in Retell

1. Go to Retell Dashboard → Agent Settings → **Post-Call Webhook**
2. Set URL: `https://<your-railway-app>.up.railway.app/call-complete`
3. Trigger: `call_analyzed`
4. Retell will POST after each call once AI analysis is complete (~30–60s delay)

---

## Session Object Schema

Each call gets an in-memory session created on first `session_store.get(call_id)`:

```python
{
  "history":                [],        # list of {role, content} turns
  "state":                  "INTRO",   # current state machine state
  "lead": {
    "name":                 "",        # from /init_session or conversation
    "company":              "",
    "industry":             "",        # auto-extracted by global industry detector
    "phone":                "",
    "stack":                ""         # discovered during qualifying
  },
  "slots": {
    "email":                None,      # captured during MEETING_SCHEDULING
    "meeting_format":       None,      # "online" / "in-person"
    "contact_name":         None
  },
  "qualification_signals":  [],        # list of discovered pain points
  "pending_scheduling":     False,
  "meeting_confirmed":      False,
  "meeting_requested":      False,
  "company_pitch_delivered":False,
  "industry_pitch_delivered":False,
  "use_case_discussed":     False,
  "qualified_lead":         False,
  "finalized":              False,
  "used_chunks":            [],        # vector chunks already used (dedup RAG)
  "asked_discovery_signals":[]
}
```

---

## API Endpoints

| Method | Path                    | Description                                      |
|--------|-------------------------|--------------------------------------------------|
| WS     | `/llm-websocket/{call_id}` | Retell Custom LLM WebSocket                  |
| POST   | `/call-complete`        | Retell post-call webhook → Google Sheets         |
| POST   | `/v1/chat/completions`  | OpenAI-compatible endpoint (streaming supported) |
| POST   | `/chat`                 | Direct chat (test/debug)                         |
| POST   | `/init_session`         | Pre-seed session with lead data                  |
| POST   | `/debug/chroma`         | Inspect vector store retrieval for a query       |
| GET    | `/health`               | Health check                                     |

---

## Hallucination Guard

The Tier 3 LLM response is post-processed to remove invented client references that violate the no-false-reference rule:

```
"We've helped a prominent manufacturer..." 
→ "Organizations in the Manufacturing space have seen significant improvements with our solution."

"We've worked with a leading enterprise..."
→ "Teams in the Manufacturing space have benefited from our solution."
```

---

## Key Design Decisions

### Why `update_only` is handled only in INTRO

Retell fires `update_only` events whenever the transcript updates while bot TTS is playing (barge-in). During the welcome message, if the user says "Hello", this event is the only way to catch it — `response_required` fires only after TTS ends. Outside INTRO, barge-in is not actionable (the user is interrupting a pitch, not a question) so we let TTS finish.

### Why one response per call via `update_only`

Multiple `update_only` events fire in rapid succession as ASR refines the same utterance ("Hello." → "Hello?" → "Hello."). Each would trigger a separate response that interrupts the previous TTS, resulting in silence. The `_update_only_fired` set ensures exactly one response fires; all others are silently dropped.

### Why `response_required` is gated after `update_only`

After the `update_only` path handles the greeting, Retell still fires `response_required` for the same utterance. The `_update_only_fired` + `_last_processed` check in the `response_required` handler blocks this duplicate without time dependency (time-based dedup can expire if LLM latency exceeds 3 seconds).

### Why Groq gpt-oss-20b

Sales calls require sub-2-second response latency. Groq's hardware inference achieves ~500 tokens/s, keeping Tier 3 responses under 2 seconds. Larger models (70B) were tested and showed 4–6s latency, which kills conversational flow.

(This model was previously `llama-3.1-8b-instant`; Groq decommissioned it on 2026-08-16 and it was replaced in-place with `openai/gpt-oss-20b`. `src/rag_pipeline.py` separately used `llama-3.3-70b-versatile` — also decommissioned the same day — for a fuller conversational RAG chain; that's now `openai/gpt-oss-120b`. That chain is not currently imported by `app.py`, so it isn't in the live request path, but the model reference has been migrated regardless.)

### Why Gemini embeddings for RAG + intent

A single embedding API handles both the vector store (ingestion + retrieval) and the semantic intent classifier. This reduces the number of API providers to manage. Intent vectors are pre-embedded and cached to disk (`intent_cache.pkl`) so cold starts don't re-embed.

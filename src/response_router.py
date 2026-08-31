import re
import os
import logging
from typing import Optional, Dict, Any
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

logger = logging.getLogger("ResponseRouter")

# INITIALIZE GROQ - Using gpt-oss-20b for ultra-low latency (< 1s)
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
GROQ_MODEL = "openai/gpt-oss-20b"

# ============================================================================
# CALL FLOW (4 stages — first-discovery-call script)
#
#   1. WELCOME  (sent directly by app.py before any state logic runs)
#      "Hi, I am AI Sales Assistant from E16 AI... May I know your job role?"
#      -> session starts in state INTRO
#
#   2. PITCH  (state INTRO -> QA)
#      Whatever the prospect says first (their job role, "who are you",
#      "hello", confusion, a question — anything except an outright
#      rejection/wrong-number) gets the mandated PITCH_STATEMENT, verbatim,
#      every time. This is deliberately unconditional — see MANDATORY
#      WELCOME PITCH note below for why.
#
#   3. Q&A  (state QA)
#      Any further prospect question is answered by the LLM, grounded in
#      the two products only. Once the prospect signals they have no more
#      questions (or after QA_QUESTION_CAP questions), move on.
#
#   4. EMAIL COLLECTION (state EMAIL_COLLECTION -> CLOSED)
#      Ask for their email, capture it, deliver the closing statement, end
#      the call.
#
# The objective of this call is narrow: confirm the number is correct and
# detect interest — NOT to qualify or book a meeting. There is no industry
# collection, discovery questionnaire, or meeting-scheduling stage.
# ============================================================================

class SessionStore:
    def __init__(self):
        self.data: Dict[str, Dict[str, Any]] = {}

    def get(self, session_id: str) -> Dict[str, Any]:
        if session_id not in self.data:
            self.data[session_id] = {
                "history": [],
                "state": "INTRO",  # INTRO -> QA -> EMAIL_COLLECTION -> CLOSED
                "lead": {"name": "", "company": "", "industry": "", "phone": ""},
                "slots": {"email": None},
                "used_chunks": [],
                "finalized": False,
                "qa_question_count": 0,
                "email_ask_count": 0,
                "silence_count": 0,
            }
        return self.data[session_id]

    def save(self, session_id: str, session: Dict[str, Any]):
        self.data[session_id] = session

session_store = SessionStore()

# MANDATORY WELCOME PITCH — single source of truth, delivered verbatim on every call,
# immediately after the greeting. Both product pitches must reach every prospect
# without fail, so this text is hardcoded rather than LLM-generated (which can
# drop/merge/truncate instructions) and is NOT gated behind the multi-turn
# INTRO → INDUSTRY_COLLECTION → INDUSTRY_PITCH state progression, which a prospect
# may never complete. Used by app.py for every welcome send, and by the
# GREETING-in-INTRO fallback below. Do not remove either product sentence.
MANDATORY_WELCOME_PITCH = (
    "Hi! I'm the AI Sales Assistant from E16 AI, a company based in Chennai. "
    "We help companies to improve safety and digitise quality detections. The AI ML Powered PPE Safety System to catch non-compliance in real time and prevent workplace accidents. The AI ML Powered Quality Anomaly Detection System detects defective parts in real time. Are you in quality, safety, human resource, maintenance, operations job role, who takes care of implementing AI ML Artificial Intelligence Machine Learning technology?"
)

# PRODUCT/SERVICE CLARIFICATION SPEECH — single source of truth, delivered verbatim
# (never LLM-paraphrased) whenever the prospect asks for more clarification on what
# E16 AI's products/services actually do, at any point after the welcome pitch.
# Matched in FAQ_PATTERNS below. Do not alter the wording — deliver as-is.
PRODUCT_SERVICE_CLARIFICATION = (
    "We help enterprises automate operations and improve safety — our AI-Powered PPE "
    "Safety Compliance & Workplace Hazard Detection System uses computer vision to catch "
    "PPE non-compliance in real time and prevent workplace accidents, and our AI-Powered "
    "Quality Defective Parts Anomaly Detection & Intelligent Part Verification System "
    "detects defective parts on the production line in real time to cut waste and improve "
    "product quality."
)

def validate_business_rules(session: Dict[str, Any], action: str, state_after: str = None) -> bool:
    """Validates business rules before allowing a state transition or action."""
    if action == "request_email" and not session.get("meeting_confirmed"):
        logger.info("INVALID_EMAIL_REQUEST")
        return False
        
    if action == "schedule_meeting" and not session.get("qualified_lead"):
        logger.info("INVALID_SCHEDULING_REQUEST")
        return False

    if action == "transition_meeting_ask":
        score = len(session.get("qualification_signals", []))
        if score < 2 and not session.get("qualified_lead"):
            logger.info("INVALID_MEETING_ASK_REQUEST")
            return False

    return True

def transition_state(session: Dict[str, Any], event: str) -> None:
    """Centralized state transition handling.
    Updates session['state'] based on current state and event.
    Logs the transition.
    """
    state_before = session.get("state", "INTRO")
    state_after = state_before
    # Define transitions
    if event == "rejection":
        state_after = "CLOSED"
    elif event == "reset_to_discovery":
        state_after = "DISCOVERY"
    elif state_before == "INTRO" and event == "interest_confirmed":
        state_after = "INDUSTRY_COLLECTION"
    elif state_before == "INDUSTRY_COLLECTION" and event == "industry_provided":
        state_after = "INDUSTRY_PITCH"
    elif state_before == "INDUSTRY_PITCH" and event == "positive_response":
        state_after = "DISCOVERY"
    elif state_before in ("DISCOVERY", "INDUSTRY_PITCH") and event == "qualified_lead":
        session["qualified_lead"] = True
        state_after = "MEETING_ASK"
    elif state_before == "MEETING_ASK" and event == "meeting_accepted":
        state_after = "MEETING_SCHEDULING"
    elif state_before == "MEETING_SCHEDULING" and event == "meeting_details_collected":
        state_after = "MEETING_BOOKED"

    if state_after == "MEETING_ASK" and not validate_business_rules(session, "transition_meeting_ask"):
        return
    if state_after == "MEETING_SCHEDULING" and not validate_business_rules(session, "schedule_meeting"):
        return

    # Fallback: retain current state
    session["state"] = state_after
    if state_before != state_after:
        logger.info(f"STATE_CHANGE | from={state_before} | to={state_after} | reason={event}")

INTENT_EXAMPLES = {
    "schedule_meeting": [
        "book a call", "schedule a demo", "can we connect", "let's discuss further",
        "can someone reach out", "can we talk next week", "setup a meeting", "would love a demo",
        "how about next week", "does tuesday work", "at 3pm tomorrow"
    ],
    "goodbye": [
        "bye", "talk later", "thanks", "see you", "goodbye", "nothing else", "perfect"
    ],
    "discovery": [
        "tell me more", "explain that", "give me details", "how does it work",
        "what projects have you done", "tell me about eduverse", "how do you help"
    ],
    "question": [
        "how does that work", "what does that mean", "can you explain", "what is that",
        "how does your solution help", "what exactly do you do", "where are you based",
        "how much does it cost", "what industries do you serve", "who are your clients"
    ],
    "meeting_accepted": [
        "online", "virtual", "zoom", "teams", "in person", "remote", "let's do it online",
        "an online meeting works", "sure online is fine", "i prefer virtual", "video call works"
    ],
}

class IntentClassifier:
    def __init__(self):
        self.embeddings = get_embeddings()
        self.intent_vectors = {}
        self._build_vectors()

    def _build_vectors(self):
        cache_path = "intent_cache.pkl"
        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                self.intent_vectors = pickle.load(f)
            return

        logger.info("📡 Embedding intent examples (API call)...")
        try:
            for intent, examples in INTENT_EXAMPLES.items():
                vectors = self.embeddings.embed_documents(examples)
                self.intent_vectors[intent] = vectors
            
            with open(cache_path, "wb") as f:
                pickle.dump(self.intent_vectors, f)
            logger.info("✅ Intent vectors cached to disk")
        except Exception as e:
            logger.error(f"❌ Intent Embedding API Error: {e}. AI will continue with reduced intent accuracy.")

    def detect(self, message: str) -> Dict[str, Any]:
        try:
            query_vector = self.embeddings.embed_query(message)
        except Exception as e:
            logger.error(f"⚠️ Intent Embedding API Error (likely daily rate limit): {e}")
            return {"intent": "other", "confidence": 0.5}
        best_intent = "other"
        best_score = 0
        
        for intent, vectors in self.intent_vectors.items():
            for vector in vectors:
                # Cosine similarity
                score = np.dot(query_vector, vector) / (np.linalg.norm(query_vector) * np.linalg.norm(vector))
                if score > best_score:
                    best_score = score
                    best_intent = intent
        
        logger.info(f"🎯 Semantic Intent: {best_intent} ({best_score:.3f})")
        return {"intent": best_intent, "confidence": float(best_score)}

intent_classifier = IntentClassifier()

# Per-turn semantic cache.  Cleared at the top of every get_response() call so
# different turns never share a result.  Within one turn, all three call sites
# (get_global_intent pre-check, get_global_intent rescue, detect_intent fallback)
# share the single embedding computation.
_sem_turn_cache: dict = {}

def _cached_detect(message: str) -> dict:
    if message not in _sem_turn_cache:
        _sem_turn_cache[message] = intent_classifier.detect(message)
    return _sem_turn_cache[message]

ENDING_KEYWORDS = [
    "thanks", "thank you", "bye", "okay", "ok", "see you", "talk later", 
    "cool", "perfect", "great", "sounds good", "nothing else"
]

NEW_TOPIC_KEYWORDS = [
    "price", "cost", "how much", "can you", "do you", "tell me about", 
    "product", "platform", "eduverse", "xr blocks", "ar maintenance"
]

# FOLLOW-UP DETECTION KEYWORDS - Tightened to avoid stealing Tier 2 questions
FOLLOW_UP_KEYWORDS = [
    r"^\s*(that|it|this|them)\s*$",  # single word responses
    r"\btell me more\b",
    r"\bexplain (that|it|this|more)\b",
    r"\bmore details?\b",
    r"\belaborate\b",
    r"\bgo on\b",
    r"\band then\b",
]

FAQ_PATTERNS = [
    {
        "patterns": [r"^\s*(hi|hello|hey|greetings)\b.*$"],
        "answer": "Hello again! I'm the AI Sales Assistant from E16 AI, located in Chennai. We build customised AI and ML solutions for engineering companies."
    },
    {
        "patterns": [
            r"\bnot interested\b",
            r"\bnot\s+interested\b",
            r"\bdon't call me\b",
            r"\bdont call me\b",
            r"\bremove me\b",
            r"\bstop calling\b",
            r"\bstop contacting\b",
            r"\bno\b.*\bthank(s| you)\b",
            r"\bno thank you\b",
            r"\bno thanks\b",
            r"\bnot (really )?interested\b",
            r"\bi('m| am) not interested\b",
            r"\bwe('re| are) not interested\b",
            r"\bnot the right time\b",
            r"\bnot a good time\b",
            r"\bplease don't call\b",
            r"\bdo not call\b",
        ],
        "answer": "NOT_INTERESTED_END"
    },
    {
        "patterns": [
            r"^\s*(hi|hello|hey|greetings)\b.*$"
        ],
        "answer": "Hello! I'm the E16 AI assistant, a company located in Chennai. We build AI (Artificial Intelligence) and ML (Machine Learning) solutions for enterprises. Are you in quality, safety, human resource, maintenance, operations job role, who takes care of implementing AI ML Artificial Intelligence Machine Learning technology??"
    },
    {
        "patterns": [
            r"\bwho are you\b",
            r"\bwho r u\b",
            r"\bwho('s| is) this\b",
            r"\bwho dis\b",
            r"\bwhat are you\b",
            r"\babout you\b",
            r"\byour name\b",
            r"\bwhat('s| is) your name\b",
            r"\bintroduce yourself\b",
            r"\btell me about yourself\b",
            r"\btell me about the company\b",
            r"\bwhat is e16\b",
            r"\bwhat do you do\b",
            r"\babout e16\b",
            r"\bwhat does e16 do\b",
            r"\bwhat does (the company|your company) do\b",
            r"\bwhat do you guys do\b",
        ],
        "answer": "We help enterprises prevent workplace accidents with our AI-Powered PPE Safety Compliance & Workplace Hazard Detection System, and improve product quality with our AI-Powered Quality Defective Parts Anomaly Detection System. Are there manual processes on your team you'd like to automate or improve?"
    },
    {
        # Prospect asking for more clarification on the products/services themselves
        # (distinct from "who are you" identity questions above). Answered with the
        # exact mandated PRODUCT_SERVICE_CLARIFICATION speech, verbatim, every time.
        "patterns": [
            r"\btell me more about (your |)(products?|services?|solutions?)\b",
            r"\b(more|further) (details?|information|info)\s*(about|on)\s*(your |)(products?|services?|solutions?)\b",
            r"\bwhat (products?|services?|solutions?) do you (offer|provide|have|sell)\b",
            r"\bcan you (explain|elaborate on|tell me more about) (your |)(products?|services?|solutions?)\b",
            r"\bexplain (your |)(products?|services?|solutions?)\b",
            r"\b(more|clarif\w*) (about|on) (your |)(products?|services?|solutions?)\b",
            r"\bwhat (exactly )?do (your |)(products?|services?|solutions?) do\b",
            r"\btell me more about what you (offer|do|provide)\b",
            r"\bcan you (give|provide) (me )?(more )?(details?|information|info) (about|on) (your |)(products?|services?|solutions?)\b",
        ],
        "answer": PRODUCT_SERVICE_CLARIFICATION
    },
    {
        "patterns": [
            r"are you (an? )?(ai|bot|robot|machine|computer)",
            r"am i (talking|speaking) to (an? )?(ai|bot|human)",
            r"are you real", r"are you a real person",
            r"is this a (real|human|actual) person", r"are you human",
        ],
        "answer": "I'm an AI sales assistant from E16 AI, a company located in Chennai — not a human, but happy to answer your questions."
    },
    {
        "patterns": [
            r"\btell me more about (your |)(products?|services?|solutions?)\b",
            r"\b(more|further) (details?|information|info)\s*(about|on)\s*(your |)(products?|services?|solutions?)\b",
            r"\bwhat (products?|services?|solutions?) do you (offer|provide|have|sell)\b",
            r"\bcan you (explain|elaborate on|tell me more about) (your |)(products?|services?|solutions?)\b",
            r"\bexplain (your |)(products?|services?|solutions?)\b",
            r"\b(more|clarif\w*) (about|on) (your |)(products?|services?|solutions?)\b",
            r"\bwhat (exactly )?do (your |)(products?|services?|solutions?) do\b",
            r"\btell me more about what you (offer|do|provide)\b",
            r"\bcan you (give|provide) (me )?(more )?(details?|information|info) (about|on) (your |)(products?|services?|solutions?)\b",
        ],
        "answer": PRODUCT_SERVICE_CLARIFICATION
    },
    {
        "patterns": [r"cost", r"pric", r"how much", r"charges", r"fees", r"budget"],
        "answer": "Pricing depends on the scope of deployment — it varies based on the number of sites, cameras, and features needed. Our team can share exact numbers once they follow up with you."
    },
]

def match_faq(message: str) -> Optional[str]:
    """Tier 1: instant regex match against hand-written FAQ answers (QA stage onward)."""
    cleaned = message.strip()
    no_punct = re.sub(r'[^\w\s]', '', cleaned).strip()
    for item in FAQ_PATTERNS:
        if _matches_any(item["patterns"], cleaned, no_punct):
            return item["answer"]
    return None

def clean_for_voice(text: str) -> str:
    """Remove bullet points, numbering, and formatting for voice output."""
    text = re.sub(r'^\s*[\d\.\)]+\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*[\-\*•]\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'\*\*|__', '', text)
    return " ".join(text.split()).strip()

def _strip_invented_references(response: str, industry: str = "your sector") -> str:
    """Strip invented customer references the LLM sometimes adds despite instructions."""
    response = re.sub(
        r"\bwe'?ve helped (a |an |one )?(prominent |leading |major |top |well-known )?[\w\s]{2,40}"
        r"(manufacturer|company|organization|firm|client|enterprise|business)\b[^.!?]*[.!?]",
        f"Organizations in the {industry} space have seen significant improvements with our solution.",
        response, flags=re.IGNORECASE,
    )
    response = re.sub(
        r"\bwe'?ve worked with (a |an |one )?(prominent |leading |major |top )?[\w\s]{2,40}"
        r"(manufacturer|company|organization|firm|client|enterprise|business)\b[^.!?]*[.!?]",
        f"Teams in the {industry} space have benefited from our solution.",
        response, flags=re.IGNORECASE,
    )
    return response

def _fast_groq_call(prompt: str, max_tokens: int = 80) -> str:
    completion = groq_client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model=GROQ_MODEL,
        temperature=0.6,
        max_tokens=max_tokens,
    )
    return completion.choices[0].message.content.strip()

# ── Q&A intent classification ───────────────────────────────────────────
QUESTION_SIGNALS = [
    r"\?",
    r"^\s*(what|how|why|when|where|who|which|can|could|do|does|is|are|will|would)\b",
    r"\btell me\b", r"\bexplain\b", r"\belaborate\b", r"\bmore about\b",
]
NO_MORE_QUESTIONS_PHRASES = {
    "no", "nope", "nothing", "nothing else", "no thanks", "no thank you",
    "not for now", "that's all", "thats all", "that's it", "thats it",
    "i'm good", "im good", "all good", "no more questions",
    "not right now", "i think that's it", "i think thats it", "ok",
    "okay", "sounds good", "great", "perfect", "cool", "fine", "alright",
    "sure", "no i'm good", "no im good", "i'm fine", "im fine",
}

def classify_qa_turn(message: str) -> str:
    """Returns 'question' | 'done' | 'ambiguous' for a message during the QA stage."""
    cleaned = message.strip().lower().rstrip(".,!")
    if any(re.search(p, cleaned, re.IGNORECASE) for p in QUESTION_SIGNALS):
        return "question"
    words = cleaned.split()
    if len(words) <= 5 and cleaned in NO_MORE_QUESTIONS_PHRASES:
        return "done"
    return "ambiguous"

def classify_qa_turn_llm(message: str) -> str:
    """LLM fallback for ambiguous turns — cheap YES/NO classification."""
    try:
        prompt = (
            f"A prospect on a sales call said: \"{message}\"\n"
            f"Are they asking a question or requesting more information? Reply YES or NO only."
        )
        answer = _fast_groq_call(prompt, max_tokens=5).strip().upper()
        return "question" if "YES" in answer else "done"
    except Exception as e:
        logger.error(f"QA classifier fallback failed: {e}")
        return "done"  # fail toward wrapping up the call, not looping

_DISCLOSURE_WORDS = {
    "located", "location", "headquarter", "office", "founded", "founder",
    "employees", "staff", "team size", "investors", "funding", "revenue",
    "clients", "customers", "countries", "regions",
    "accuracy", "percent", "precision", "recall", "uptime",
    "benchmark", "success rate", "detection rate", "false positive",
}

def build_qa_answer(message: str, session: Dict[str, Any], vector_store) -> str:
    """Tier 3: LLM-generated answer, grounded only in the two E16 AI products."""
    msg_lower = message.lower()
    if any(w in msg_lower for w in _DISCLOSURE_WORDS):
        logger.info(f"🔢 Off-topic/metric keyword detected → disclosure | msg={message!r}")
        return DISCLOSURE_FALLBACK

    context = ""
    try:
        docs = vector_store.similarity_search(message, k=3)
        context = "\n".join(d.page_content[:400] for d in docs)
    except Exception as e:
        logger.error(f"⚠️ Vector search failed: {e}")

    prompt = f"""You are an AI Sales Assistant for E16 AI, a company based in Chennai.
E16 AI builds two things, and ONLY these two:
1. AI-Powered PPE Safety Compliance & Workplace Hazard Detection System — computer vision that catches PPE non-compliance in real time and prevents workplace accidents.
2. AI-Powered Quality Defective Parts Anomaly Detection & Intelligent Part Verification System — detects defective parts on the production line in real time, cutting waste and improving product quality.

RETRIEVED CONTEXT (use only if relevant; never invent facts not present here or above):
\"\"\"
{context}
\"\"\"

The prospect asked: "{message}"

RULES:
- Answer directly in 1-2 sentences, natural spoken style. No lists, no markdown.
- Only talk about the two products above. Never mention XR, VR, AR, Spatial AI, or any other product.
- Never invent statistics, percentages, client names, locations, team size, or any fact not explicitly given above.
- If you don't have a confident, grounded answer, reply with exactly: "{DISCLOSURE_FALLBACK}"
- Do not ask a new question. Do not request contact details — that is handled separately.
"""
    try:
        answer = _fast_groq_call(prompt, max_tokens=90)
    except Exception as e:
        logger.error(f"Groq QA call failed: {e}")
        return DISCLOSURE_FALLBACK
    industry = session.get("lead", {}).get("industry") or "your sector"
    return _strip_invented_references(clean_for_voice(answer), industry)

# ── Main entry point ────────────────────────────────────────────────────
def _get_response_inner(message: str, session_id: str, vector_store) -> Dict[str, Any]:
    session = session_store.get(session_id)
    history = session["history"]
    state = session.get("state", "INTRO")

    # 0. Stay closed once closed.
    if state == "CLOSED":
        res = "Have a great day!"
        return {"response": res, "tier": 1, "streamed": False, "end_call": True}

    # 1. Rejection / wrong-number check — every state, ends the call.
    if check_rejection(message):
        transition_to_closed(session)
        history.append({"role": "user", "content": message})
        history.append({"role": "agent", "content": REJECTION_END_MESSAGE})
        session_store.save(session_id, session)
        return {"response": REJECTION_END_MESSAGE, "tier": 1, "streamed": False, "end_call": True}

    # 2. STAGE 2 — PITCH. Any non-rejection reply to the welcome gets the
    #    mandated pitch statement, unconditionally, then moves to Q&A.
    if state == "INTRO":
        session["state"] = "QA"
        history.append({"role": "user", "content": message})
        history.append({"role": "agent", "content": PITCH_STATEMENT})
        session_store.save(session_id, session)
        logger.info("STATE_CHANGE | from=INTRO | to=QA | reason=pitch_delivered")
        return {"response": PITCH_STATEMENT, "tier": 1, "streamed": False}

    # 3. STAGE 3 — Q&A.
    if state == "QA":
        # A volunteered email short-circuits straight to closing.
        email_match = EMAIL_REGEX.search(message)
        if email_match:
            session["slots"]["email"] = email_match.group(0)
            transition_to_closed(session)
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": CLOSING_STATEMENT})
            session_store.save(session_id, session)
            return {"response": CLOSING_STATEMENT, "tier": 1, "streamed": False, "end_call": True}

        faq_hit = match_faq(message)
        if faq_hit:
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": faq_hit})
            session_store.save(session_id, session)
            return {"response": faq_hit, "tier": 1, "streamed": False}

    # CHECK_PRESENCE — user checking if the bot is still on the line (non-INTRO states).
    # Resume the last unanswered question without changing state.
    if global_intent == "CHECK_PRESENCE":
        if True:
            last_bot_entry = next((h for h in reversed(history) if h["role"] == "agent"), None)
            if last_bot_entry:
                last_content = last_bot_entry["content"].strip()
                sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', last_content) if s.strip()]
                last_q = next((s for s in reversed(sentences) if s.endswith('?')), None) \
                         or (sentences[-1] if sentences else last_content)
                res = f"Yes, I'm here! {last_q}"
            else:
                state_now = session.get("state", "INTRO")
                if state_now == "INTRO":
                    res = "Hi! I am AI Sales assistant from E16 AI, a company located in Chennai. Is this a good time to speak?"
                elif state_now == "DISCOVERY":
                    res = "Yes, I'm here! Let's continue — where were we?"
                elif state_now in ("MEETING_ASK", "MEETING_SCHEDULING"):
                    res = "Yes, still here! Should we go ahead and get that meeting booked?"
                else:
                    res = "Yes, I'm here! Could you tell me a bit about your industry?"
            logger.info(f"📡 CHECK_PRESENCE handled | STATE={session['state']}")
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": res})
            session_store.save(session_id, session)
            return {"response": res, "tier": 1, "streamed": False}
        # _deliver_check_presence=False → fall through to Tier 3 for pitch

    # GREETING in INTRO state.
    # Two sub-cases:
    # A) Welcome already sent (history has a bot turn) — re-ask the pending question.
    # B) No prior history (welcome TTS playing via update_only path) — deliver the
    #    canonical welcome pitch so the user always hears the same message.
    if global_intent == "GREETING" and session.get("state") == "INTRO":
        last_bot_entry = next((h for h in reversed(history) if h["role"] == "agent"), None)
        if last_bot_entry:
            sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', last_bot_entry["content"].strip()) if s.strip()]
            last_q = next((s for s in reversed(sentences) if s.endswith('?')), None) \
                     or "Is this a good time to speak?"
            res = f"Yes, hello! {last_q}"
            logger.info("📡 GREETING-in-INTRO handled (welcome already sent) | re-asking pending question")
        else:
            res = "Hi! I am AI Sales Assistant speaking from E16 AI, a company located in Chennai. Is this a good time to speak?"
            logger.info("📡 GREETING-in-INTRO handled (no history) | delivering welcome pitch")
        history.append({"role": "user", "content": message})
        history.append({"role": "agent", "content": res})
        session_store.save(session_id, session)
        return {"response": res, "tier": 1, "streamed": False}

    # Immediate meeting transition across ALL states (Priority 2)
    if global_intent == "MEETING_REQUEST":
        session["meeting_confirmed"] = True
        # If user explicitly requests a visit/demo, bypass guards and go to MEETING_SCHEDULING
        _early_states = ("INDUSTRY_PITCH", "DISCOVERY", "MEETING_ASK")
        if session["state"] in _early_states:
            session["qualified_lead"] = True
            session["meeting_ask_sent"] = True
            session["state"] = "MEETING_SCHEDULING"
            logger.info("🚀 Explicit MEETING_REQUEST → MEETING_SCHEDULING directly")
        else:
            transition_state(session, "meeting_accepted")
        session["pending_scheduling"] = False
        logger.info("🚀 MEETING_REQUEST -> meeting_confirmed=True, transitioning via transition_state")
    is_question = (global_intent in ("QUESTION", "REQUEST_MORE_INFO", "OBJECTION"))
    is_discussion = (global_intent == "FOLLOW_UP_DISCUSSION")
    is_other = (global_intent == "OTHER")

    # If we are in INDUSTRY_COLLECTION and successfully extracted the industry,
    # override OTHER intent to allow transition to INDUSTRY_PITCH
    if session["state"] == "INDUSTRY_COLLECTION" and session.get("lead", {}).get("industry", "").strip():
        is_other = False

    # If pitch not delivered yet in INDUSTRY_PITCH, treat OTHER as neutral → Tier 3 delivers pitch
    if is_other and session["state"] == "INDUSTRY_PITCH" and not session.get("pitch_delivered"):
        is_other = False

    # Early state downgrade for FOLLOW_UP_DISCUSSION
    if is_discussion:
        state_before = session["state"]
        if state_before in ["MEETING_SCHEDULING", "MEETING_ASK"]:
            transition_state(session, "reset_to_discovery")
            session["pending_scheduling"] = False
            session["qualification_signals"] = []
            logger.info(f"🗣️ FOLLOW_UP_DISCUSSION | Downgrading state from {state_before} to DISCOVERY")

    INFORMATIONAL_KEYWORDS = [
        "explain", "tell me", "what is", "how does", "describe",
        "what are", "give me", "show me", "project", "product",
        "service", "industry", "training", "ar", "vr", "xr"
    ]

    if session["state"] in ["MEETING_BOOKED", "CLOSED"] and any(kw in msg_lower for kw in INFORMATIONAL_KEYWORDS):
        logger.info("🆕 Informational query detected after booking — resetting to DISCOVERY")
        transition_state(session, "reset_to_discovery")
        session["finalized"] = False
    # 2. NEW TOPIC DETECTION (REOPEN)
    if session["state"] == "CLOSED":
        # Changed mind after rejection — detect affirmative + meeting intent
        _changed_mind_signals = ["actually", "wait", "yes", "okay", "let's", "lets", "schedule", "do it", "go ahead", "changed my mind"]
        _is_changed_mind = (
            global_intent in ("MEETING_REQUEST", "AFFIRMATIVE") or
            (global_intent == "QUESTION" and any(w in msg_lower for w in _changed_mind_signals))
        )
        if _is_changed_mind and len(session.get("qualification_signals", [])) >= 1:
            logger.info("🔄 Changed mind detected — reopening to MEETING_ASK")
            session["state"] = "MEETING_ASK"
            session["finalized"] = False
            session["meeting_confirmed"] = False
        elif any(kw in msg_lower for kw in NEW_TOPIC_KEYWORDS):
            logger.info("🆕 New topic detected — reopening session")
            transition_state(session, "reset_to_discovery")
            session["finalized"] = False
        # Reset depth on topic switch even mid-conversation
        session["detail_depth"] = 0

    initial_state = session["state"]

    # Global email capture — fires before Q count so email is never missed regardless of intent
    _msg_for_email = message
    if " at " in msg_lower and ("dot" in msg_lower or "@" not in msg_lower):
        _msg_for_email = msg_lower.replace(" dot ", ".").replace(" at ", "@").replace(" ", "")
    if not session["slots"].get("email") and ("@" in message or "@" in _msg_for_email):
        _email_found = re.search(r'[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}',
                                 _msg_for_email if "@" in _msg_for_email else message)
        if _email_found:
            session["slots"]["email"] = _email_found.group(0)
            session["slots"]["email_confirmed"] = True
            session["state"] = "MEETING_SCHEDULING"
            session["meeting_confirmed"] = True
            session["slots"]["meeting_format"] = session["slots"].get("meeting_format") or "Online"
            _spelled_g = " - ".join("at" if c == "@" else "dot" if c == "." else c for c in _email_found.group(0))
            _confirm_res = f"Got it. Spelling your email: {_spelled_g}. Is that correct?"
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": _confirm_res})
            session_store.save(session_id, session)
            logger.info(f"📧 Global email capture (early) → email={_email_found.group(0)!r}")
            return {"response": _confirm_res, "tier": 1, "streamed": False}

    # Email-response gate — fires whenever bot's last turn asked for email.
    # YES → start email collection; email provided → already caught above; anything else → end call.
    if session["state"] not in ("MEETING_SCHEDULING", "MEETING_BOOKED", "CLOSED", "INTRO"):
        _last_bot_raw = next((h["content"] for h in reversed(history) if h["role"] == "agent"), "")
        _last_bot_lc = _last_bot_raw.lower()
        _bot_asked_email = any(kw in _last_bot_lc for kw in ("email", "e-mail", "mail id", "email id", "email address"))
        if _bot_asked_email:
            _affirm_set = {"yes", "yeah", "yep", "sure", "ok", "okay", "absolutely", "go ahead", "please", "of course"}
            _msg_words = set(re.sub(r"[^\w\s]", "", msg_lower).split())
            _is_affirm = bool(_msg_words & _affirm_set) and len(_msg_words) < 6
            if _is_affirm:
                logger.info("✅ User confirmed email ask → moving to MEETING_SCHEDULING")
                session["meeting_confirmed"] = True
                session["qualified_lead"] = True
                session["state"] = "MEETING_SCHEDULING"
                session["slots"]["meeting_format"] = session["slots"].get("meeting_format") or "Online"
                _email_prompt = "Could I get your email address so our team can send you the calendar invite?"
                history.append({"role": "user", "content": message})
                history.append({"role": "agent", "content": _email_prompt})
                session_store.save(session_id, session)
                return {"response": _email_prompt, "tier": 1, "streamed": False}
            else:
                logger.info(f"📵 Non-affirmative after email ask ({message!r}) → ending call")
                session["finalized"] = True
                history.append({"role": "user", "content": message})
                history.append({"role": "agent", "content": "No problem at all. Have a great day!"})
                session_store.save(session_id, session)
                return {"response": "No problem at all. Have a great day!", "tier": 1, "streamed": False, "end_call": True}

    # Track user question count (post-INTRO only)
    # Count=1 → answer + push to MEETING_ASK (demo ask)
    # Count=2 → AI disclosure + ask for email
    _DISCLOSURE_MSG = (
        "I'm sorry — I'm just an AI assistant from E16 AI, a company located in Chennai. "
        "Could I get your email address so our team can reach out to you directly?"
    )
    if global_intent in ("QUESTION", "REQUEST_MORE_INFO"):
        user_q_count = session.get("user_question_count", 0) + 1
        session["user_question_count"] = user_q_count
        logger.info(f"❓ User question count: {user_q_count}")
        if user_q_count == 2 and initial_state not in ("MEETING_ASK", "MEETING_SCHEDULING", "MEETING_BOOKED", "CLOSED"):
            session["qualified_lead"] = True
            transition_state(session, "qualified_lead")
            logger.info("🚀 User question count=2 → pushing to MEETING_ASK")
        if user_q_count >= 3:
            res = _DISCLOSURE_MSG
            logger.info("🤖 User question count=3 → AI disclosure + email ask")
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": res})
            session_store.save(session_id, session)
            return {"response": res, "tier": 1, "streamed": False}

    # If intent=OTHER in active sales states, run a quick Groq check to see if
    # the user is actually asking a question (_q_words missed it — "can", "will",
    # "is", "are", "could" etc.). If YES, flip to QUESTION so universal interrupt fires.
    if is_other and initial_state in ("INDUSTRY_PITCH", "DISCOVERY", "MEETING_ASK"):
        _is_q = _fast_groq_call(
            f'User said: "{message}". Are they asking a question about the product or service? '
            f'Reply YES or NO only.',
            max_tokens=5
        ).strip().upper()
        logger.info(f"🔍 OTHER→question check | groq={_is_q!r}")
        if _is_q.startswith("Y"):
            is_other = False
            is_question = True
            user_q_count = session.get("user_question_count", 0) + 1
            session["user_question_count"] = user_q_count
            logger.info(f"❓ OTHER reclassified as QUESTION | user_q_count={user_q_count}")
            if user_q_count == 2 and initial_state not in ("MEETING_ASK", "MEETING_SCHEDULING", "MEETING_BOOKED", "CLOSED"):
                session["qualified_lead"] = True
                transition_state(session, "qualified_lead")
                logger.info("🚀 User question count=2 (via OTHER) → pushing to MEETING_ASK")
            if user_q_count >= 3:
                res = _DISCLOSURE_MSG
                logger.info("🤖 User question count=3 (via OTHER) → AI disclosure + email ask")
                history.append({"role": "user", "content": message})
                history.append({"role": "agent", "content": res})
                session_store.save(session_id, session)
                return {"response": res, "tier": 1, "streamed": False}

    has_discovery = any(kw in msg_lower for kw in ["project", "explain", "tell me", "show me", "work", "know", "first", "before", "atleast"])
    has_scheduling = any(kw in msg_lower for kw in ["book", "meeting", "schedule", "demo"])
    if has_discovery and has_scheduling:
        logger.info("🔀 Compound intent — answering discovery first")
        session["pending_scheduling"] = True

    # 0.5. AFFIRMATIVE HANDLER: Intercept "Yes" to greeting
    AFFIRMATIVE_WORDS = {"yes", "yeah", "yep", "sure", "ok", "okay", "absolutely", "definitely", "why not", "y"}
    msg_words_clean = set(re.sub(r'[^\w\s]', '', msg_lower).split())
    if history and msg_words_clean.intersection(AFFIRMATIVE_WORDS) and len(msg_words_clean) < 5:
        last_bot_entry = next((h for h in reversed(history) if h["role"] == "agent"), None)
        last_bot = last_bot_entry["content"].lower() if last_bot_entry else ""
        
        action = resolve_affirmative(last_bot)
        logger.info(f"📋 Affirmative action resolved: {action}")
        
        if action == "ask_industry":
            # Transition: INTRO → INDUSTRY_PITCH
            if session["state"] == "INTRO":
                transition_state(session, "interest_confirmed")
                logger.info("🚀 INTRO → INDUSTRY_PITCH (affirmative via transition_state)")
                session_store.save(session_id, session)
            # Fall through to Tier 3 — system prompt now controls the pitch
        elif action == "scheduling":
            if session["state"] == "MEETING_ASK":
                session["meeting_confirmed"] = True
                transition_state(session, "meeting_accepted")
                logger.info("🚀 MEETING_ASK → MEETING_SCHEDULING (affirmative, meeting_confirmed=True)")
            elif session["state"] == "DISCOVERY":
                # Safety guard: DISCOVERY must flow through MEETING_ASK first.
                # The qualification scorer handles the DISCOVERY → MEETING_ASK transition;
                # do not shortcut directly to MEETING_SCHEDULING here.
                logger.info(
                    "⚠️ Affirmative 'scheduling' blocked in DISCOVERY state — "
                    "MEETING_ASK transition handled by qualification scorer"
                )
            else:
                session["meeting_confirmed"] = True
                transition_state(session, "meeting_accepted")
            session_store.save(session_id, session)
        elif action == "set_online":
            session["slots"]["meeting_format"] = "Online"
            transition_state(session, "meeting_accepted")
            session_store.save(session_id, session)

    MAYBE_WORDS = {"maybe", "perhaps", "possibly", "might", "could be", "not sure", "unsure", "i think so"}
    msg_cleaned = msg_lower.strip().rstrip("?.!,")
    if msg_cleaned in MAYBE_WORDS and history and session["state"] == "INTRO":
        last_bot_entry = next((h for h in reversed(history) if h["role"] == "agent"), None)
        last_bot = last_bot_entry["content"] if last_bot_entry else ""
        history_str = _build_history_str(history)
        
        # Calculate confirmed facts locally in this scope
        history_text_full = " ".join(h["content"].lower() for h in history if h["role"] == "user")
        confirmed_facts = []
        if any(kw in history_text_full for kw in ["manufactur", "automotive", "industrial"]):
            confirmed_facts.append("Industry: Manufacturing/Automotive")
        if any(kw in history_text_full for kw in ["education", "school", "university", "moodle", "lms"]):
            confirmed_facts.append("Industry: Education")
        if any(kw in history_text_full for kw in ["healthcare", "hospital", "clinic"]):
            confirmed_facts.append("Industry: Healthcare")
        if any(kw in history_text_full for kw in ["cctv", "camera", "existing camera"]):
            confirmed_facts.append("Has existing CCTV infrastructure")
        if any(kw in history_text_full for kw in ["sap", "erp", "crm", "salesforce", "oracle"]):
            confirmed_facts.append("Uses enterprise software (SAP/ERP/CRM)")
        if any(kw in history_text_full for kw in ["manual", "don't use", "no system", "nothing", "don't have"]):
            confirmed_facts.append("No existing AI/automation system — low maturity prospect")
        if any(kw in history_text_full for kw in ["computer vision", "ai", "machine learning", "automation"]):
            confirmed_facts.append("Already uses some AI/automation")
        if any(kw in history_text_full for kw in ["priority", "important", "yes it is", "that is a priority"]):
            confirmed_facts.append("Confirmed interest/priority")
        confirmed_str = "\n".join(f"- {f}" for f in confirmed_facts) if confirmed_facts else "Nothing yet"

        prompt = f"""You are Ai sales assistant, a senior solutions consultant at E16 AI.
The prospect just said "maybe" or expressed uncertainty.

LAST BOT MESSAGE: {last_bot}
CONFIRMED FROM CONVERSATION: {confirmed_str}
LEAD INDUSTRY: {session.get('lead', {}).get('industry', 'Unknown')}

RECENT HISTORY:
{history_str}

INSTRUCTION:
- Treat "maybe" as mild interest — do NOT restart discovery.
- Acknowledge their uncertainty naturally: "That's fair..."  or "Totally understandable..."
- Give ONE specific, concrete business outcome that addresses their hesitation.
- End with a low-commitment ask: "Would it be worth a quick 15-minute look?"
- Max 2 sentences, 30 words. Warm and natural.
"""
        res = _fast_groq_call(prompt, max_tokens=60)
        history.append({"role": "user", "content": message})
        history.append({"role": "agent", "content": EMAIL_ASK})
        session_store.save(session_id, session)
        logger.info("STATE_CHANGE | from=QA | to=EMAIL_COLLECTION | reason=no_more_questions")
        return {"response": EMAIL_ASK, "tier": 1, "streamed": False}

    # 4. STAGE 4 — EMAIL COLLECTION.
    if state == "EMAIL_COLLECTION":
        email_match = EMAIL_REGEX.search(message)
        if email_match:
            session["slots"]["email"] = email_match.group(0)
            transition_to_closed(session)
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": CLOSING_STATEMENT})
            session_store.save(session_id, session)
            return {"response": CLOSING_STATEMENT, "tier": 1, "streamed": False, "end_call": True}

        cleaned = message.strip().lower().rstrip(".,!")
        decline_words = {"no", "nope", "not comfortable", "i don't want to", "i dont want to", "rather not", "no thanks"}
        session["email_ask_count"] = session.get("email_ask_count", 0) + 1

        if cleaned in decline_words or session["email_ask_count"] > EMAIL_ATTEMPT_CAP:
            transition_to_closed(session)
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": CLOSING_STATEMENT_NO_EMAIL})
            session_store.save(session_id, session)
            return {"response": CLOSING_STATEMENT_NO_EMAIL, "tier": 1, "streamed": False, "end_call": True}

        # Accept a spoken-form email as-is if it looks email-ish but the regex missed it
        # (e.g. "john at gmail dot com").
        if "@" in cleaned or " at " in cleaned or "dot com" in cleaned or "dot in" in cleaned:
            session["slots"]["email"] = message.strip()
            transition_to_closed(session)
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": CLOSING_STATEMENT})
            session_store.save(session_id, session)
            return {"response": CLOSING_STATEMENT, "tier": 1, "streamed": False, "end_call": True}

        res = "Sorry, I didn't catch that — could you repeat your email address?"
        history.append({"role": "user", "content": message})
        history.append({"role": "agent", "content": res})
        session_store.save(session_id, session)
        return {"response": res, "tier": 1, "streamed": False}

    # Fallback — should be unreachable.
    logger.warning(f"UNKNOWN_STATE | state={state!r}")
    session["state"] = "QA"
    session_store.save(session_id, session)
    return {"response": "Sorry, could you say that again?", "tier": 1, "streamed": False}

def transition_to_closed(session: Dict[str, Any]) -> None:
    session["state"] = "CLOSED"
    session["finalized"] = True

def get_response(message: str, session_id: str, vector_store) -> Dict[str, Any]:
    try:
        return _get_response_inner(message, session_id, vector_store)
    except Exception as e:
        logger.error(f"Response routing error: {e}")
        return {"response": "I'm having a technical moment. Could you repeat that?", "tier": 1, "streamed": False}

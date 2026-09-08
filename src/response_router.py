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
#      the two products only. "Why are you calling / what's the purpose /
#      what's the matter" style questions are answered with the same
#      PITCH_STATEMENT (see FAQ_PATTERNS). Once the prospect signals they
#      have no more questions (or after QA_QUESTION_CAP questions), move on.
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

# PITCH STATEMENT — single source of truth, delivered verbatim (never LLM-paraphrased):
#   (a) unconditionally, the first time the prospect replies to the welcome (INTRO -> QA), and
#   (b) whenever the prospect later asks why they're being called / what the purpose of the
#       call is / what the matter is (matched in FAQ_PATTERNS below).
# It restates why E16 AI is reaching out and what the two products do, in first person, so it
# reads naturally as a direct answer to "why are you calling me?" Do not alter the wording.
PITCH_STATEMENT = (
    "The reason for my call is that E16 AI helps engineering and manufacturing companies "
    "improve workplace safety and product quality using AI. Our AI-Powered PPE Safety "
    "Compliance & Workplace Hazard Detection System uses computer vision to catch safety-gear "
    "violations in real time and prevent accidents, and our AI-Powered Quality Defective Parts "
    "Anomaly Detection System spots defective parts on the production line as they happen. "
    "I'm reaching out to see if either of those would be useful for your team."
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

# EMAIL ASK — single source of truth for the email-collection prompt (stage 4, and the
# silence-reminder fallback in app.py).
EMAIL_ASK = "Could I get your email address so our team can send you more details?"

# Closing / rejection / disclosure statements — single source of truth.
CLOSING_STATEMENT = (
    "Perfect, thank you! I've noted your email, and our team will follow up with more "
    "details shortly. Have a great day!"
)
CLOSING_STATEMENT_NO_EMAIL = "No problem at all — thanks so much for your time today. Have a great day!"
REJECTION_END_MESSAGE = "No problem at all — I'll make sure you're not contacted again. Have a great day!"
DISCLOSURE_FALLBACK = (
    "That's a great question — I don't have that specific detail on hand, but I'll make "
    "sure our team follows up with the full information."
)

EMAIL_REGEX = re.compile(r'[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}')
QA_QUESTION_CAP = 3   # after this many QA answers, move on to email collection
EMAIL_ATTEMPT_CAP = 2  # after this many failed email attempts, close without email

REJECTION_PATTERNS = [
    r"\bnot interested\b",
    r"\bdon'?t call me\b",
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
    r"\bplease don'?t call\b",
    r"\bdo not call\b",
    r"\bwrong number\b",
    r"\byou('ve| have) got the wrong number\b",
    r"\bno one (here )?by that name\b",
]

def check_rejection(message: str) -> bool:
    """Stage 1: outright rejection or wrong-number check, evaluated every state."""
    cleaned = message.strip().lower()
    return any(re.search(p, cleaned) for p in REJECTION_PATTERNS)

FAQ_PATTERNS = [
    {
        "patterns": [r"^\s*(hi|hello|hey|greetings)\b.*$"],
        "answer": "Hello! I'm the E16 AI assistant, a company located in Chennai. We build AI (Artificial Intelligence) and ML (Machine Learning) solutions for enterprises. Are you in quality, safety, human resource, maintenance, operations job role, who takes care of implementing AI ML Artificial Intelligence Machine Learning technology?"
    },
    {
        # "Why are you calling / what's the purpose / what's the matter" — the prospect
        # wants to know why they're being called. Answer with the mandated PITCH_STATEMENT,
        # verbatim, every time.
        "patterns": [
            r"\bwhat('s| is) the purpose\b",
            r"\bpurpose of (this |your )?call\b",
            r"\bwhat('s| is) the matter\b",
            r"\bwhy (are you|r u) calling\b",
            r"\bwhy (did|do) you call\b",
            r"\bwhy are you calling me\b",
            r"\bwhat('s| is) this (about|regarding)\b",
            r"\bwhat('s| is) this call about\b",
            r"\breason for (this |your )?call\b",
            r"\bwhat do you want\b",
        ],
        "answer": PITCH_STATEMENT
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

def _matches_any(patterns, cleaned: str, no_punct: str) -> bool:
    return any(re.search(p, cleaned, re.IGNORECASE) or re.search(p, no_punct, re.IGNORECASE) for p in patterns)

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

        # Tier 1 — hand-written FAQ answers, including "why are you calling me?"
        # style questions, which get the mandated PITCH_STATEMENT.
        faq_hit = match_faq(message)
        if faq_hit:
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": faq_hit})
            session_store.save(session_id, session)
            return {"response": faq_hit, "tier": 1, "streamed": False}

        # Tier 2 — has the prospect signaled they're done asking questions?
        turn_type = classify_qa_turn(message)
        if turn_type == "ambiguous":
            turn_type = classify_qa_turn_llm(message)
        if turn_type == "done":
            session["state"] = "EMAIL_COLLECTION"
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": EMAIL_ASK})
            session_store.save(session_id, session)
            logger.info("STATE_CHANGE | from=QA | to=EMAIL_COLLECTION | reason=no_more_questions")
            return {"response": EMAIL_ASK, "tier": 1, "streamed": False}

        # Tier 3 — LLM-generated answer, grounded in the two products only.
        answer = build_qa_answer(message, session, vector_store)
        session["qa_question_count"] = session.get("qa_question_count", 0) + 1
        history.append({"role": "user", "content": message})

        if session["qa_question_count"] >= QA_QUESTION_CAP:
            session["state"] = "EMAIL_COLLECTION"
            answer = f"{answer} {EMAIL_ASK}"
            logger.info("STATE_CHANGE | from=QA | to=EMAIL_COLLECTION | reason=question_cap_reached")

        history.append({"role": "agent", "content": answer})
        session_store.save(session_id, session)
        return {"response": answer, "tier": 3, "streamed": False}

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

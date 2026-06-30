import re
import os
import time
import logging
from typing import Optional, Dict, Any, List, Union
from dotenv import load_dotenv
from groq import Groq
from src.embeddings import get_vector_store

load_dotenv()

logger = logging.getLogger("ResponseRouter")

# INITIALIZE GROQ - Switched to 8B-Instant for ultra-low latency (< 1s)
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
GROQ_MODEL = "llama-3.1-8b-instant" 

import dateparser
import numpy as np
import pickle
from src.embeddings import get_embeddings

# IN-MEMORY SESSION STORAGE (Designed for Redis swapping)
class SessionStore:
    def __init__(self):
        self.data = {}

    def get(self, session_id: str) -> Dict[str, Any]:
        logger.info(f"📋 Session requested: {session_id}")
        if session_id not in self.data:
            self.data[session_id] = {
                "history": [],
                "state": "INTRO",
                "lead": {
                    "name": "",
                    "company": "",
                    "industry": "",
                    "phone": "",
                    "stack": ""  # will be filled during conversation
                },
                "slots": {"email": None, "meeting_format": None, "contact_name": None},
                "pending_scheduling": False,
                "used_chunks": [],
                "finalized": False,
                "qualification_signals": [],
                "asked_discovery_signals": [],
                "meeting_confirmed": False,
                "company_pitch_delivered": False,
                "industry_pitch_delivered": False,
                "meeting_requested": False,
                "use_case_discussed": False,
                "qualified_lead": False
            }
        return self.data[session_id]

    def save(self, session_id: str, session: Dict[str, Any]):
        self.data[session_id] = session

session_store = SessionStore()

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
        "patterns": [
            r"\bwrong number\b",
            r"\bwrong person\b",
            r"\bnot me\b",
            r"\byou have the wrong number\b",
            r"\bplease hang up\b",
            r"\bplease end call\b",
            r"\bend the call\b",
            r"\bend call\b",
            r"\bhang up\b",
            r"\bend\s+the\s+call\b",
            r"\bstop\s+the\s+call\b",
            r"\bend\s+this\s+call\b",
            r"\bi\s+want\s+to\s+end\b",
            r"\bplease\s+end\b",
            r"\bstop\s+calling\s+me\b"
        ],
        "answer": "WRONG_NUMBER_END"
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
        "answer": "Hello! I'm the E16 AI assistant. We build AI (Artificial Intelligence) and ML (Machine Learning) solutions for enterprises. Is this a good time to speak?"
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
        "patterns": [
            r"are you (an? )?(ai|bot|robot|machine|computer)",
            r"am i (talking|speaking) to (an? )?(ai|bot|human)",
            r"are you real",
            r"are you a real person",
            r"is this a (real|human|actual) person",
            r"are you human",
        ],
        "answer": "I'm an AI sales assistant from E16 AI — not a human, but I can give you all the details you need. We help enterprises automate operations and improve safety using AI. Is this a good time to speak?"
    },
    {
        "patterns": [
            r"cost",
            r"pric",
            r"how much",
            r"charges",
            r"fees",
            r"budget",
        ],
        "answer": "Pricing depends on the scope of deployment — it varies based on the number of sites, cameras, and features needed. The best way to get an accurate number is a quick call with our team. Would that work?"
    },
    {
        "patterns": [
            r"thank you",
            r"thanks",
            r"goodbye",
            r"bye",
        ],
        "answer": "It was great speaking with you. I'll have someone from our team follow up shortly. Have a wonderful day!"
    },
    {
        "patterns": [
            r"(do you|can you) (understand|speak|know) tamil",
            r"tamil",
            r"தமிழ்",
        ],
        "answer": "We are based in Chennai! Our AI (Artificial Intelligence) and ML (Machine Learning) solutions are built for enterprise clients across India. Is this a good time to speak?"
    },
]

def get_other_prompt(session: Dict[str, Any], next_discovery_q=None) -> str:
    """Generates a dedicated prompt for the OTHER intent to safely maintain state without side effects."""
    state = session.get("state", "INTRO")

    discovery_clarification = "Clarify their point or ask them to repeat/elaborate. DO NOT ask a new discovery question."
    if next_discovery_q:
        _, next_q_text = next_discovery_q
        # Build prohibition so the LLM can't resurrect an already-asked question
        asked_signals = set(session.get("asked_discovery_signals", []))
        current_signal = next_discovery_q[0]
        industry = session.get("lead", {}).get("industry", "").strip() or "Generic"
        industry_key = industry if industry in DISCOVERY_QUESTIONS else "Generic"
        _already_asked = [
            q for sig, q in DISCOVERY_QUESTIONS.get(industry_key, [])
            if sig in asked_signals and sig != current_signal
        ]
        _never_ask_note = (
            " Do NOT ask: " + "; ".join(f'"{q}"' for q in _already_asked) + "."
        ) if _already_asked else ""
        discovery_clarification = f"Clarify their point or gently repeat the current question: '{next_q_text}'.{_never_ask_note}"

    return f"""You are a conversational AI representative for E16 AI.
Your ONLY goal right now is to gracefully maintain the current state of the conversation without advancing it.
The user said something neutral, ambiguous, or unclassified.

CURRENT STATE: {state}

INSTRUCTION:
1. Do NOT assume acceptance or rejection.
2. Maintain the current state gracefully.
3. Gently encourage them to continue or clarify, staying within the bounds of the current goal.
- If in DISCOVERY: {discovery_clarification}
- If in MEETING_ASK: "Just to clarify, would you be open to a short discussion?"
- If in MEETING_SCHEDULING: "Would an online meeting work for you, or would you prefer to meet in person?"
- If in EMAIL_COLLECTION: "Could you share the best email address for the invite?"
- If in INTRO: "I'm sorry — I'm just an AI assistant. I will arrange our sales team to contact you for a meeting. May I have your email ID?"
4. Limit your response to 1-2 short sentences.
5. Do NOT advance the conversation, request an email, or pitch a new capability.
"""

def get_system_prompt(session: Dict[str, Any], next_discovery_q=None) -> str:
    """Generates a dynamic system prompt based on the current conversation state."""
    state = session.get("state", "INTRO")
    lead = session.get("lead", {})
    lead_context = ""
    if lead.get("name") or lead.get("company") or lead.get("industry"):
        lead_context = f"""
LEAD CONTEXT (already known from CRM — NEVER ask for these again):
Name: {lead.get('name', 'Unknown')}
Company: {lead.get('company', 'Unknown')}
Industry: {lead.get('industry', 'Unknown')}
"""
    slots = session.get("slots", {})
    
    base_rules = """You are an AI Sales Assistant for E16 AI.
IDENTITY: AI Assistant. Professional, punchy, direct.
Never say you are Maya, a human sales rep. You are an AI assistant.
RULES: 1-2 natural sentences (max 35 words). Use contractions. No lists.
PRODUCT FOCUS: E16 AI's two primary products are (1) AI-Powered PPE Safety Compliance & Workplace Hazard Detection System and (2) AI-Powered Quality Defective Parts Anomaly Detection & Intelligent Part Verification System. Always pitch these two products specifically — never give vague generic AI responses.
CONTEXT: Use ONLY retrieved company knowledge. Specifics like "PPE Safety", "Anomaly Detection", "defective parts" are preferred.
HALLUCINATION GUARD: Never invent facts. If unsure, offer a specialist callback.
CONVERSATIONAL EXCEPTION: If the user complains about your behavior (e.g., "why are you repeating yourself", "you are a bot"), apologize naturally, briefly acknowledge it, and gently steer back to their industry needs. You do not need to use the retrieved knowledge for apologies.
HALLUCINATION RULES: Never invent percentages, statistics, client names, team sizes, locations, or languages not explicitly in the context. If the answer is not in the context say exactly: That is a great question — let me have one of our specialists follow up with you on that. Can I get your contact details?
STATISTICS RULE: Never use percentages, numbers, or metrics unless they appear word-for-word in the context below. If no metric is in the context, describe the outcome qualitatively instead. Example: say 'significantly reduced injuries' not '30% fewer injuries'.
INDUSTRY LOCK: Never mention, assume, or reference a specific industry (manufacturing, education, healthcare, etc.) unless the user has explicitly stated it in the conversation history. If no industry has been confirmed in history, your response must ask "What industry are you in?" before discussing any solutions, projects, or use cases.
"""
    base_rules += lead_context

    if state == "CLOSED":
        return base_rules + """
STATE: CLOSED (Meeting booked or user said goodbye).
GOAL: Only provide polite acknowledgments. DO NOT ask any questions. DO NOT reopen the sales flow.
EXIT: "Thank you! Have a wonderful day."
"""

    if state == "MEETING_BOOKED":
        return base_rules + """
STATE: MEETING BOOKED.
GOAL: Confirm final details. Tell the user that our team will reach out shortly to schedule the meeting, and thank them. Do not ask any more questions.
"""

    if state == "MEETING_SCHEDULING":
        slots = session.get("slots", {})
        collected = {k: v for k, v in slots.items() if v}
        missing = [k for k, v in slots.items() if not v]

        return base_rules + f"""
STATE: MEETING SCHEDULING.

ALREADY COLLECTED (DO NOT ASK FOR THESE AGAIN):
{collected if collected else "Nothing yet"}

STILL NEEDED:
{missing if missing else "All collected — confirm and close"}

RULES:
- NEVER ask for information already in ALREADY COLLECTED above
- Only ask for ONE missing item at a time
- CRITICAL: If the missing item is 'location', your EXACT response MUST be: "Would an online meeting work for you, or do you have a preferred city/location?"
- If all slots are filled, confirm everything and say the team will follow up
- Confirmation format: "Perfect! I have your name as [name], email as [email], 
  company as [company] in [location]. Our team will reach out within 24 hours!"
- After confirming, set end_call to true
- Do not ask any more discovery questions about their business/infrastructure in this state; focus strictly on gathering these scheduling slots.
"""

    # ── INTRO ─────────────────────────────────────────────────────────────────
    if state == "INTRO":
        lead = session.get("lead", {})
        name = lead.get("name", "there")
        company = lead.get("company", "your company")
        return base_rules + f"""
STATE: INTRO.
GOAL: Warm greeting. Introduce yourself as AI Sales assistant from E16 AI. Mention that E16 AI builds AI and ML solutions solutions. End with exactly ONE question: ask if they would like to learn more about what we do.
RULES: Max 2 sentences. Do NOT pitch any specific product or project yet. Do NOT ask for their industry yet.
"""

    # ── INDUSTRY_COLLECTION ──────────────────────────────────────────────────
    if state == "INDUSTRY_COLLECTION":
        lead = session.get("lead", {})
        industry = lead.get("industry", "").strip()
        name = lead.get("name", "there")
        company = lead.get("company", "your organization")
        if industry:
            # Industry partially known — confirm it
            return base_rules + f"""
STATE: INDUSTRY_COLLECTION.
GOAL: Confirm the lead's industry before moving forward.
KNOWN INDUSTRY: {industry}

INSTRUCTION:
- Ask the prospect to confirm whether {industry} is the right sector for their organization.
- One sentence only. Do NOT pitch. Do NOT ask about challenges, processes, or automation.
- Example: "Just to confirm — you're in {industry}, right?"
"""
        else:
            return base_rules + f"""
STATE: INDUSTRY_COLLECTION.
GOAL: Collect the lead's industry before doing anything else.

INSTRUCTION:
- Ask what industry or sector their organization operates in.
- One sentence only. Do NOT pitch. Do NOT ask about challenges, processes, or automation.
- Examples:
    "What industry does your organization operate in?"
    "Could you tell me which sector you're in — manufacturing, education, healthcare, or something else?"
RULES:
- Do NOT begin discovery.
- Do NOT ask about pain points, current tools, or automation.
- Do NOT ask more than ONE question.
- Do NOT qualify the lead.
"""

    # ── INDUSTRY_PITCH ────────────────────────────────────────────────────────
    if state == "INDUSTRY_PITCH":
        lead = session.get("lead", {})
        industry = lead.get("industry", "").strip()
        next_q_text = ""
        if next_discovery_q:
            _, next_q_text = next_discovery_q

        question_instruction = ""
        if next_q_text:
            question_instruction = f'- End with EXACTLY this YES/NO qualification question (do not rephrase, reword, or replace it):\n  "{next_q_text}"'
        else:
            question_instruction = "- End with ONE simple YES/NO qualification question the prospect can answer immediately."

        return base_rules + f"""
STATE: INDUSTRY_PITCH.
GOAL: Deliver a concise, industry-relevant value proposition based on E16 AI's actual solutions.
{f'LEAD INDUSTRY: {industry}' if industry else 'LEAD INDUSTRY: Unknown — first ask what sector they operate in before pitching anything specific.'}

E16 AI's TWO core products to ALWAYS pitch together:
1. AI-Powered PPE Safety Compliance & Workplace Hazard Detection System — uses computer vision to detect PPE non-compliance in real-time, preventing workplace accidents and injuries.
2. AI-Powered Quality Defective Parts Anomaly Detection & Intelligent Part Verification System — detects defective parts on production lines in real-time, reducing waste and improving product quality.

YOUR RESPONSE MUST FOLLOW THIS EXACT STRUCTURE (4 sentences):
1. "The {industry} industry is a great fit for what we do."
2. "Our AI-Powered PPE Safety Compliance & Workplace Hazard Detection System [one benefit for {industry}]."
3. "Our AI-Powered Quality Defective Parts Anomaly Detection & Intelligent Part Verification System [one benefit for {industry}]."
4. {question_instruction if question_instruction else 'Are there manual processes on your team you would like to automate or improve?'}

RULES:
- ALL 4 sentences required. Never skip sentence 2 or 3.
- Never mention XR, VR, AR, Spatial AI.
- No invented stats. No lists.
"""

    # ── DISCOVERY ─────────────────────────────────────────────────────────────
    if state == "DISCOVERY":
        lead = session.get("lead", {})
        industry = lead.get("industry", "your sector")

        # Build a prohibition list from signals already covered this call.
        # next_discovery_q's own signal is excluded — it was just marked as asked
        # by get_next_discovery_question and is the question we WANT the LLM to ask.
        asked_signals = set(session.get("asked_discovery_signals", []))
        current_signal = next_discovery_q[0] if next_discovery_q else None
        industry_key = industry if industry in DISCOVERY_QUESTIONS else "Generic"
        _already_asked = [
            q_text for sig, q_text in DISCOVERY_QUESTIONS.get(industry_key, [])
            if sig in asked_signals and sig != current_signal
        ]
        _never_ask = (
            "\nDO NOT ask these questions — they were already asked earlier in this call:\n"
            + "\n".join(f'  - "{q}"' for q in _already_asked)
        ) if _already_asked else ""

        if next_discovery_q is None:
            # Answering a mid-discovery question, or all questions exhausted
            return base_rules + f"""
STATE: DISCOVERY.
LEAD INDUSTRY: {industry}
GOAL: Respond naturally to what the user just said using the retrieved context.
Do NOT ask a discovery question right now. End with a brief relevant observation.{_never_ask}
Max 2 sentences.
"""

        _, next_q_text = next_discovery_q
        return base_rules + f"""
STATE: DISCOVERY.
LEAD INDUSTRY: {industry}
{_never_ask}
YOUR RESPONSE MUST FOLLOW THIS EXACT TWO-PART STRUCTURE — no exceptions:

PART 1 — ACKNOWLEDGE (1 sentence, under 15 words):
Briefly acknowledge the user's last answer.
CRITICAL ACKNOWLEDGEMENT RULES:
- Never repeat, quote, paraphrase, or restate the user's message or statement (e.g., do NOT say "We do manual inspections" or "You do manual inspections").
- Start your response directly with the acknowledgement.
- Use ONLY simple, neutral acknowledgement phrases: "Got it.", "That's helpful to know.", "Makes sense.", "Understood."

PART 2 — ASK (1 sentence):
Ask EXACTLY this question — do not rephrase, reword, or replace it:
  "{next_q_text}"

RULES:
- Total response: 2 sentences only (acknowledgment + question).
- Do NOT add a third sentence.
- Do NOT volunteer information or pitch E16 AI solutions here.
- Do NOT ask a different question.
"""

    # ── MEETING_ASK ───────────────────────────────────────────────────────────
    if state == "MEETING_ASK":
        lead = session.get("lead", {})
        industry = lead.get("industry", "your sector")
        signals = session.get("qualification_signals", [])

        _SIGNAL_DESCRIPTIONS = {
            "manual_process":      "you currently rely on manual processes",
            "quality_priority":    "quality control is a priority for your team",
            "safety_priority":     "safety and compliance is a concern",
            "no_automation":       "you haven't yet adopted AI or automation tools",
            "engagement_priority": "student engagement is a priority for your institution",
            "training_challenge":  "practical or hands-on training is a challenge to deliver",
        }
        phrases = [_SIGNAL_DESCRIPTIONS[s] for s in signals if s in _SIGNAL_DESCRIPTIONS]
        if len(phrases) >= 2:
            qual_summary = f"{phrases[0].capitalize()} and {phrases[1]}"
        elif len(phrases) == 1:
            qual_summary = phrases[0].capitalize()
        else:
            qual_summary = "the operational challenges we discussed"

        return base_rules + f"""
STATE: MEETING_ASK.
LEAD INDUSTRY: {industry}
QUALIFICATION SUMMARY: {qual_summary}

YOUR RESPONSE MUST FOLLOW THIS EXACT THREE-PART STRUCTURE:
1. SUMMARY (1 sentence): Start with "Based on what you've shared, {qual_summary}."
2. RELEVANCE (1 sentence): Explain concisely why E16 AI is the right fit for this specific challenge. Use retrieved context.
3. ASK (1 sentence): "I will arrange our sales to contact you for a meeting. May I have your email ID?"

RULES:
- Exactly 3 sentences. No more, no less.
- Do NOT ask any discovery questions.
- Do NOT collect scheduling details — that happens next.
- Do NOT ask about online or in-person preference.
"""

    # ── Emergency Safety Fallback ─────────────────────────────────────────────
    # This block should never be reached in normal conversation flow.
    # All production states (INTRO, INDUSTRY_COLLECTION, INDUSTRY_PITCH, DISCOVERY,
    # MEETING_ASK, MEETING_SCHEDULING, MEETING_BOOKED, CLOSED) have dedicated handlers above.
    # If this fires, it means an unrecognised or corrupted state was encountered.
    logger.warning(f"FALLBACK_PROMPT_REACHED | state={state} — no dedicated handler matched")
    return base_rules + f"""
STATE: {state} (unrecognised — emergency fallback active).

GOAL: Keep the conversation alive gracefully without advancing any sales workflow.

INSTRUCTION:
1. Acknowledge what the user said naturally in 1 sentence.
2. Respond helpfully using only the retrieved context below.
3. If you need to ask anything, ask at most ONE neutral clarification question.

CRITICAL RULES:
- Do NOT ask qualifying questions.
- Do NOT probe pain points or current processes.
- Do NOT attempt to qualify the lead.
- Do NOT make a meeting suggestion.
- Do NOT decide what the next discovery topic should be.
- Do NOT advance the state of the conversation.
- Max 2 sentences. No lists. No invented facts.
"""

def clean_for_voice(text: str) -> str:
    """Remove bullet points, numbering, and formatting for voice output."""
    text = re.sub(r'^\s*[\d\.\)]+\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*[\-\*\u2022]\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'\*\*|__', '', text)
    text = " ".join(text.split())
    return text.strip()


def match_regex(message: str) -> Optional[str]:
    """Tier 1: Instant regex match against hand-written FAQ answers."""
    cleaned = message.strip()
    # Create a punctuation-free version to ensure trailing dots don't break word boundaries
    no_punct = re.sub(r'[^\w\s]', '', cleaned).strip()
    
    for item in FAQ_PATTERNS:
        for pattern in item["patterns"]:
            if re.search(pattern, cleaned, re.IGNORECASE) or re.search(pattern, no_punct, re.IGNORECASE):
                return item["answer"]
    return None


def is_robotic_list(text: str) -> bool:
    """Detects if a chunk is just a list of items."""
    words = text.split()
    if len(words) < 5: return False
    capitals = sum(1 for w in words if w and w[0].isupper())
    return (capitals / len(words)) > 0.3


def try_direct_retrieval(message: str, vector_store, session: Dict[str, Any]) -> Optional[str]:
    """Tier 2: Return knowledge base chunk directly if confidence is high."""
    try:
        results = vector_store.similarity_search_with_score(message, k=2)
        if not results:
            return None

        doc = None
        distance = None
        for r_doc, r_dist in results:
            content_preview = r_doc.page_content.strip()[:50]
            if content_preview not in session["used_chunks"]:
                doc = r_doc
                distance = r_dist
                session["used_chunks"].append(content_preview)
                break
                
        if not doc:
            return None

        content = doc.page_content.strip()
        
        # Log distance for visibility
        logger.info(f"Tier 2 attempt: distance={distance:.3f}")

        if distance <= 0.55 and not is_robotic_list(content):
            GARBAGE_PHRASES = [
                "eager to discuss",
                "explore collaboration",
                "thank you for considering",
                "feel free to reach out",
                "looking forward to",
                "please contact us",
                "for more information",
            ]
            if any(phrase in content.lower() for phrase in GARBAGE_PHRASES):
                logger.info("Tier 2 rejected garbage chunk")
                return None

            if len(content) <= 350:
                return clean_for_voice(content)
            else:
                sentences = content.split('. ')
                trimmed = '. '.join(sentences[:2])
                if not trimmed.endswith('.'):
                    trimmed += '.'
                return clean_for_voice(trimmed)

    except Exception as e:
        logger.error(f"Tier 2 error: {e}")

    return None

# States where the user is actively in the sales flow
ACTIVE_SALES_STATES = {"INTRO", "INDUSTRY_PITCH", "DISCOVERY", "MEETING_ASK", "MEETING_SCHEDULING"}

def detect_question_intent(message: str) -> bool:
    """Returns True if the user asks a question, requests more info, or interrupts."""
    msg_lower = message.lower().strip()
    
    if "?" in message:
        return True
        
    QUESTION_PATTERNS = [
        r"\bi\s+(want|wanna)\s+to?\s+know\s+about\b",
        r"\btell me about\b",
        r"\bwhat does e16 do\b",
        r"\bwhat (exactly\s+)?does e16 do\b",
        r"\bwhat solutions do you (offer|provide)\b",
        r"\bwhat exactly is e16\b",
        r"\bwho is e16\b",
        r"\bcan you explain your\b",
        r"\bexplain your solutions\b",
        r"\btell me more\b",
        r"\bi want to know more\b",
        r"\bi wanna know more\b",
        r"\bhow can you help me\b",
        r"\bhow you can help\b",
        r"\bexplain that\b",
        r"\bcan you explain\b",
        r"\bhow does that work\b",
        r"\bwhat exactly\b",
        r"\bwhat projects\b",
        r"\bbefore scheduling\b",
        r"\bbefore that\b",
        r"\bunderstand more\b",
        r"\bmore information first\b",
        r"\bshow me\b",
        r"\bgive me\b",
        r"\bwhat have you\b",
        r"\bwhat are\b",
        r"\bwhat is\b",
        r"\b(want|wanna)\s+(to\s+)?know\s+(what|how|why|who|where)\b",
    ]

    for pattern in QUESTION_PATTERNS:
        if re.search(pattern, msg_lower):
            return True
    return False

def detect_follow_up_discussion(message: str, history: List[Dict]) -> bool:
    """Returns True if the user engages with the assistant's previous explanation."""
    msg_lower = message.lower().strip()
    
    last_bot_entry = next((h for h in reversed(history) if h["role"] == "agent"), None)
    if not last_bot_entry or len(last_bot_entry["content"].split()) < 10:
        return False

    ENGAGEMENT_PATTERNS = [
        r"\bthat makes sense\b",
        r"\bthat sounds useful\b",
        r"\bthat could help\b",
        r"\bi can see that working\b",
        r"\bit would help teachers\b",
        r"\bit would help\b",
        r"\bthat seems valuable\b",
        r"\binteresting\b",
        r"\bgood to know\b",
        r"\bit can make it easier\b",
        r"\bit makes it easier\b"
    ]
    for pattern in ENGAGEMENT_PATTERNS:
        if re.search(pattern, msg_lower):
            return True
            
    if ("help" in msg_lower or "easier" in msg_lower or "simpler" in msg_lower or "better" in msg_lower) and len(msg_lower.split()) > 4:
        return True

    return False

def detect_discovery_response(message: str) -> bool:
    """Returns True when the user is sharing info about their process/setup/priorities.
    These are answers to qualification questions — NOT questions, NOT info requests."""
    msg_lower = message.lower().strip()

    # If it's a question, it is NOT a discovery answer
    if message.strip().endswith("?"):
        return False

    DISCOVERY_PATTERNS = [
        # Short negative answers to discovery questions
        r"^\s*(no|nope|nah|not yet|not currently|not really|we don.?t|don.?t have)\s*[\.\!]?\s*$",
        # Current process / tooling declared
        r"\b(we|our|i) (currently|do|use|have|rely on|run|operate|handle|manage)\b",
        r"\beverything is (manual|automated|done by hand|outsourced)\b",
        r"\b(all|mostly|mainly|still) (manual|automated|paper.based)\b",
        r"\bno (system|tool|software|platform|automation|ai|technology) in place\b",
        r"\bdon'?t (have|use|rely on|own) (any|a|an)\b",
        r"\b(we|our team|the team) (inspect|check|monitor|track|measure|review|audit|record) (manually|by hand|visually|on paper)\b",
        # Existing tech / infrastructure
        r"\b(we|our) (use|have|deploy|run|rely on|work with) (ai|computer vision|cameras|cctv|erp|sap|crm|moodle|lms|automation|ml|sensors|iot)\b",
        r"\b(already|currently) (have|using|deployed|set up|running|implemented)\b",
        r"\bwe (installed|bought|purchased|integrated|built|developed)\b",
        # Priorities / challenges stated as facts
        r"\b(quality|safety|compliance|efficiency|productivity|cost|accuracy|speed|waste|downtime)(?:\s+\w+){0,2}\s+is\s+(?:\w+\s+){0,2}(priority|important|key|critical|essential)\b",
        r"\bthat('?s| is) (a |our |top |main )?(priority|challenge|problem|issue|pain point|concern)\b",
        r"\b(we|our company|our team) (struggle|face|deal with|experience|encounter|have)\b.*(issue|problem|challenge|gap|bottleneck)\b",
        # Process descriptions
        r"\b(we|our) (process|workflow|pipeline|line|operation|plant|factory|site) (is|are|runs|operates)\b",
        r"\b(we|i) (work in|operate in|are in|specialize in)\b",
        # Self-disclosure of no system
        r"\b(we|i) (don'?t|do not) (have|use|own|rely on)\b",
    ]

    for pattern in DISCOVERY_PATTERNS:
        if re.search(pattern, msg_lower):
            return True
    return False


def extract_qualification_signals(message: str, session: Dict[str, Any]) -> Dict[str, Any]:
    """Extract structured qualification data from a discovery answer and persist in session."""
    msg_lower = message.lower()
    qual = session.setdefault("qualification", {})

    # Inspection method
    if re.search(r"(manual|by hand|visually|paper.based|on paper)", msg_lower):
        qual["inspection_method"] = "manual"
    elif re.search(r"(automated|computer vision|camera|ai.based|sensor)", msg_lower):
        qual["inspection_method"] = "automated"

    # AI maturity
    if re.search(r"(no ai|no automation|don.?t use ai|nothing in place|no system)", msg_lower):
        qual["ai_maturity"] = "none"
    elif re.search(r"(computer vision|machine learning|ml|deep learning|neural|ai)", msg_lower):
        if qual.get("ai_maturity") != "none":  # don't overwrite "none"
            qual["ai_maturity"] = "some"

    # Infrastructure
    if re.search(r"(cctv|camera|existing camera)", msg_lower):
        qual["has_cctv"] = True
    if re.search(r"(erp|sap|oracle|crm|salesforce)", msg_lower):
        qual["has_enterprise_software"] = True
    if re.search(r"(moodle|lms|learning management)", msg_lower):
        qual["has_lms"] = True

    # Priorities
    if re.search(r"(quality|accuracy|defect|anomaly).{0,30}(priority|important|key)", msg_lower):
        qual["quality_priority"] = True
    if re.search(r"(safety|ppe|compliance|incident).{0,30}(priority|important|key)", msg_lower):
        qual["safety_priority"] = True
    if re.search(r"(efficiency|productivity|throughput|cost|waste).{0,30}(priority|important|key)", msg_lower):
        qual["efficiency_priority"] = True

    session["qualification"] = qual
    return qual


# Matches bare affirmatives AND the spoken-voice continuations that follow them in natural
# conversation ("yes we do", "yes we have", "yes we are", etc.).
# The trailing optional group covers the most common voice patterns without opening the
# gate to full sentences — anything beyond 3 words is handled by the explicit rules above.
_AFFIRM_CTX = (
    r"^(yes|yeah|yep|sure|absolutely|correct|exactly|right|definitely)"
    r"(\s+(we\s+(do|have|are|did|can|would)|i\s+(do|have|am|did)|it\s*(is|does|has)"
    r"|indeed|of\s+course))?[.,!]?\s*$"
)

# Named signals mapped to (message_pattern, optional_bot_context_pattern)
# Bot context pattern lets a short "yes" inherit meaning from the question that was just asked.
_SIGNAL_RULES = [
    # Explicit process declarations
    (r"\b(manual|by hand|visually|manually|on paper)\b", None, "manual_process"),
    (r"\b(no|don.?t|not).{0,20}(ai|computer vision|cv|automation|system in place)\b", None, "no_automation"),
    (r"\b(haven.?t|have not).{0,20}(implemented|deployed|adopted).{0,20}(ai|automation|computer vision)\b", None, "no_automation"),
    # Quality / safety / engagement stated as priority or challenge
    (r"\b(quality|defect|anomaly).{0,25}(priority|important|key|challenge|issue|problem)\b", None, "quality_priority"),
    (r"\b(safety|ppe|incident|injury|accident).{0,25}(priority|concern|challenge|issue|important)\b", None, "safety_priority"),
    (r"\b(engag|student.{0,10}engag).{0,25}(priority|challenge|issue|problem)\b", None, "engagement_priority"),
    (r"\b(training|practical|hands.on).{0,25}(challenge|hard|difficult|issue|problem)\b", None, "training_challenge"),
    # Affirmatives (bare or with short spoken continuations) that inherit meaning from the bot's last question
    (_AFFIRM_CTX, r"\bmanual(ly)?\b|\bby hand\b|\binspect\w*\b", "manual_process"),
    (_AFFIRM_CTX, r"\bquality\b(?!\s+inspection)|\bdefect\b|\banomaly\b", "quality_priority"),
    (_AFFIRM_CTX, r"\bsafety\b|\bppe\b|\bincident\b", "safety_priority"),
    (_AFFIRM_CTX, r"\bengag\b|\bstudent\b", "engagement_priority"),
    (_AFFIRM_CTX, r"\btraining\b|\bpractical\b|\bhands.on\b", "training_challenge"),
    (_AFFIRM_CTX, r"no.{0,15}(ai|automation|computer vision)|haven.?t.{0,15}(implemented|deployed)\b", "no_automation"),
    # Bare "no/not yet" after a bot question about AI tools → user hasn't adopted automation
    (r"^\s*(no|nope|nah|not yet|not really|haven.?t|we haven.?t|we don.?t|not currently|never|not explored)[\.\!\s]*$", r"\b(ai|computer vision|automation|explore|tool|technology|system)\b", "no_automation"),
    # "it's a priority / challenge" without naming the topic — inherit from bot context
    (r"\b(it.?s|that.?s|it is|that is).{0,15}(a |our |top )?(priority|concern|challenge|problem)\b", r"\bquality\b(?!\s+inspection)|\bdefect\b", "quality_priority"),
    (r"\b(it.?s|that.?s|it is|that is).{0,15}(a |our |top )?(priority|concern|challenge|problem)\b", r"\bsafety\b|\bppe\b", "safety_priority"),
    (r"\b(it.?s|that.?s|it is|that is).{0,15}(a |our |top )?(priority|concern|challenge|problem)\b", r"\bengag\b|\bstudent\b", "engagement_priority"),
    (r"\b(it.?s|that.?s|it is|that is).{0,15}(a |our |top )?(priority|concern|challenge|problem)\b", r"\btraining\b|\bpractical\b", "training_challenge"),
]


def score_qualification(message: str, session: Dict[str, Any]) -> int:
    """Detect named qualification signals, append unique ones to session, return current score."""
    msg_lower = message.lower().strip()
    signals: List[str] = session.setdefault("qualification_signals", [])
    history = session.get("history", [])
    last_bot_full = next((h["content"].lower() for h in reversed(history) if h["role"] == "agent"), "")

    # Narrow bot-context to the last question sentence only.
    # Using the full message lets pitch/product-description keywords (e.g. "PPE safety
    # compliance" in an INDUSTRY_PITCH) contaminate the affirmative-context rules for
    # unrelated signals — a single "Yeah." would score both manual_process AND safety_priority.
    _sentences = re.split(r'(?<=[.!?])\s+', last_bot_full)
    last_bot = next((s for s in reversed(_sentences) if '?' in s), last_bot_full)
    logger.info(f"QUAL_DEBUG | msg='{message}' | last_bot='{last_bot}' | signals={signals}")

    for msg_pattern, bot_pattern, signal_name in _SIGNAL_RULES:
        if signal_name in signals:
            continue
        if re.search(msg_pattern, msg_lower):
            if bot_pattern is None or re.search(bot_pattern, last_bot):
                signals.append(signal_name)
                logger.info(f"🎯 Qualification signal: {signal_name}")

    session["qualification_signals"] = signals
    score = len(signals)
    logger.info(f"📊 Qualification score: {score} | signals: {signals}")
    return score


# Fixed discovery question banks — one per industry, ordered by qualification priority.
# Code picks the next unasked question; the LLM never invents its own.
DISCOVERY_QUESTIONS: Dict[str, List[tuple]] = {
    "Manufacturing": [
        ("manual_process",   "Do you currently perform quality inspections manually?"),
        ("quality_priority", "Is quality control a top priority for your team?"),
        ("safety_priority",  "Are PPE or safety compliance concerns a challenge on your production lines?"),
        ("no_automation",    "Have you explored any AI or computer vision tools for inspection yet?"),
    ],
    "Education": [
        ("engagement_priority", "Is student engagement a priority for your institution right now?"),
        ("no_automation",       "Do you currently use any interactive or immersive learning tools?"),
        ("training_challenge",  "Are practical or hands-on training experiences difficult to deliver at scale?"),
    ],
    "Healthcare": [
        ("safety_priority",    "Is compliance or safety training a recurring challenge for your team?"),
        ("training_challenge", "Do your staff currently go through in-person training sessions?"),
        ("no_automation",      "Have you explored simulation-based or digital training tools?"),
    ],
    "Generic": [
        ("manual_process",   "Are there manual processes on your team you'd like to automate or improve?"),
        ("quality_priority", "Is improving output quality or reducing errors a current priority?"),
        ("no_automation",    "Have you looked at any AI or automation tools for your operations?"),
    ],
}

# Minimum number of named qualification signals required to advance to MEETING_ASK.
# Once this threshold is reached, discovery stops immediately — no further questions
# are asked regardless of how many remain in the bank.  Tune here to adjust call length.
MIN_SIGNALS_FOR_MEETING = 2


def get_next_discovery_question(session: Dict[str, Any]) -> Optional[tuple]:
    """Return the next (signal_name, question) not yet asked or already collected.
    Marks the signal as asked in session. Returns None when all questions are exhausted."""
    industry = session.get("lead", {}).get("industry", "").strip() or "Generic"
    questions = DISCOVERY_QUESTIONS.get(industry, DISCOVERY_QUESTIONS["Generic"])
    collected = set(session.get("qualification_signals", []))
    asked = session.setdefault("asked_discovery_signals", [])

    for signal_name, question in questions:
        if signal_name not in collected and signal_name not in asked:
            asked.append(signal_name)
            session["asked_discovery_signals"] = asked
            return signal_name, question

def peek_next_discovery_question(session: Dict[str, Any]) -> Optional[str]:
    """Return the next question text without marking the signal as asked.
    Used for fallback/repeat contexts where the question hasn't actually been asked yet."""
    industry = session.get("lead", {}).get("industry", "").strip() or "Generic"
    questions = DISCOVERY_QUESTIONS.get(industry, DISCOVERY_QUESTIONS["Generic"])
    collected = set(session.get("qualification_signals", []))
    asked = session.get("asked_discovery_signals", [])
    for signal_name, question in questions:
        if signal_name not in collected and signal_name not in asked:
            return question
    return None


def detect_intent(message: str, history: List[Dict[str, str]], state: str) -> Dict[str, Any]:

    msg_lower = message.lower()
    
    # Tokenize message to avoid false matches on substrings (e.g. 'am' inside 'anomaly')
    msg_words = set(msg_lower.split())
    msg_words = {re.sub(r'^[^\w]+|[^\w]+$', '', w) for w in msg_words}
    msg_words = {w for w in msg_words if w}

    schedule_words = {"book", "schedule", "demo", "meeting", "call", "next", "tomorrow", "monday", "tuesday", "wednesday", "thursday", "friday", "pm"}
    goodbye_words = {"bye", "goodbye", "thanks", "thank", "see", "nothing"}
    discovery_words = {"explain", "tell", "what", "how", "describe", "give", "show", "project", "product", "service", "training", "ar", "vr", "xr", "anomaly", "safety", "bunkering", "specialization", "solution", "projects", "atleast", "first", "before", "know", "something", "previous", "work"}
    
    intent_data = None
    if msg_words.intersection(goodbye_words) or any(phrase in msg_lower for phrase in ["thank you", "see you", "talk later", "nothing else"]):
        intent_data = {"intent": "goodbye", "confidence": 0.95}
    elif msg_words.intersection(schedule_words) or any(phrase in msg_lower for phrase in ["call me", "next week"]):
        intent_data = {"intent": "schedule_meeting", "confidence": 0.85}
    elif msg_words.intersection(discovery_words) or any(phrase in msg_lower for phrase in ["tell me", "what is", "how does", "what are", "give me", "show me"]):
        intent_data = {"intent": "discovery", "confidence": 0.90}
    elif msg_words and msg_words.issubset({"yes", "yeah", "yep", "no", "nah", "nope", "ok", "okay", "sure", "right", "oh", "hm", "hmm", "uh", "um"}):
        intent_data = {"intent": "other", "confidence": 1.0}
    else:
        # Only call expensive embeddings API if regex misses
        intent_data = _cached_detect(message)

    # Re-verify intent for state MEETING_SCHEDULING / MEETING_BOOKED
    if state in ["MEETING_SCHEDULING", "MEETING_BOOKED"]:
        if intent_data.get("intent") == "goodbye":
            # "thank you" / "thanks" alone are polite acknowledgments during scheduling,
            # not real goodbyes. Only treat as goodbye if explicit farewell words present.
            explicit_goodbyes = ["bye", "goodbye", "talk later", "see you"]
            if not any(eg in msg_lower for eg in explicit_goodbyes):
                logger.info("👋 Overriding false goodbye intent during scheduling/booking state")
                intent_data = {"intent": "other", "confidence": 0.5}

    return intent_data

def extract_slots(message: str, current_slots: Dict[str, Any], force_disable_fallbacks: bool = False) -> Dict[str, Any]:
    """Deterministic slot extraction for scheduling data."""
    msg_lower = message.lower()
    words = message.strip().split()
    # Clean words from simple trailing/leading punctuation so they pass w.isalpha()
    words = [re.sub(r'^[^\w\s]+|[^\w\s]+$', '', w) for w in words]
    words = [w for w in words if w]

    # Global set of fillers to ignore during fallbacks
    FILLERS = {
        "hi", "hey", "yes", "no", "ok", "okay", "sure", "its", "it's", "the", "from", "at",
        "when", "can", "i", "setup", "meeting", "we", "you", "he", "she", "they", "our", "us",
        "your", "my", "me", "what", "how", "who", "why", "where", "which", "want", "would",
        "like", "to", "do", "does", "did", "is", "are", "am", "was", "were", "be", "been",
        "have", "has", "had", "go", "get", "make", "take", "say", "tell", "explain", "about",
        "project", "safety", "compliance", "anomaly", "detection", "training", "vr", "ar", "mr",
        "xr", "immersive", "solutions", "for", "in", "on", "with", "an", "a", "this", "that", "these",
        "those", "please", "just", "so", "then", "well", "now", "here", "there", "some", "any", "all",
        "both", "each", "every", "other", "another", "more", "most", "some", "few", "many", "much",
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "tomorrow",
        "gang", "yo", "bro", "dude", "man", "hey", "hi", "hello", "mate",
        "buddy", "sir", "mam", "madam", "friend", "guys", "folks", "people"
    }

    # Spoken email normalization
    normalized_for_email = message.lower().strip()
    normalized_for_email = re.sub(r'\s+at\s+|\s+\[at\]\s+|\s+@\s+', '@', normalized_for_email)
    normalized_for_email = re.sub(r'\s+dot\s+|\s+\[dot\]\s+|\s+\.\s+', '.', normalized_for_email)
    normalized_for_email = normalized_for_email.replace("g mail", "gmail").replace("hot mail", "hotmail").replace("ya hoo", "yahoo")
    
    # Remove spaces inside email if any (e.g. "ruhan @ gmail . com" -> "ruhan@gmail.com")
    email_like = re.search(r'[\w\.-]+\s*@\s*[\w\.-]+\s*\.\s*\w+', normalized_for_email)
    
    # Normal regex search on original message
    email_match = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', message)
    
    if email_match:
        current_slots["email"] = email_match.group(0)
    elif email_like:
        clean_email = email_like.group(0).replace(" ", "")
        current_slots["email"] = clean_email

    # Meeting format detection
    online_match = re.search(r'\b(?:online|virtual|zoom|teams|google meet|remote|video)\b', message, re.IGNORECASE)
    offline_match = re.search(r'\b(?:offline|in.person|in person|physical|office|visit|face.to.face)\b', message, re.IGNORECASE)
    if online_match and not current_slots.get("meeting_format"):
        current_slots["meeting_format"] = "Online"
    elif offline_match and not current_slots.get("meeting_format"):
        current_slots["meeting_format"] = "In-Person"

    return current_slots


def extract_contact_name(message: str) -> Optional[str]:
    """Extract a full name spoken in response to 'Could you please spell your full name?'"""
    msg = message.strip().rstrip(".!?,")
    for prefix in ("my name is", "it's", "it is", "i'm", "i am", "name is", "that's", "this is", "spelled"):
        if msg.lower().startswith(prefix):
            msg = msg[len(prefix):].strip().rstrip(".!?,")
            break
    words = msg.split()
    # Handle spelled-out names: "R u h a n n" → "Ruhann"
    if len(words) >= 2 and all(len(w) == 1 and w.isalpha() for w in words):
        return words[0].upper() + "".join(w.lower() for w in words[1:])
    if 1 <= len(words) <= 5 and all(re.match(r"^[a-zA-Z\-'\.]+$", w) for w in words):
        return msg
    return None


def get_groq_response_with_state(message: str, context: str, session: Dict[str, Any], is_question: bool = False, is_discussion: bool = False, next_discovery_q=None, is_other: bool = False) -> str:
    """Tier 3: Generate response using Groq + Llama with state machine context."""
    history = session["history"]
    is_summary_request = any(word in message.lower() for word in ["summarize", "summarise", "summary"])
    
    # Dynamic window for summary
    history_window = -20 if is_summary_request else -5
    history_str = ""
    for turn in history[history_window:]:
        history_str += f"{turn['role'].upper()}: {turn['content']}\n"

    # DETAIL MODE: expand on last answer without fetching new facts
    detail_instruction = ""
    is_detail = session.get("detail_mode")
    if is_detail:
        detail_instruction = """
DETAIL MODE: The user wants technical specifics. Provide ONE highly precise technical detail about E16 AI's flagship projects (e.g., YOLOv8, TensorRT, NVIDIA Jetson for PPE; deep learning CNNs, PaddleOCR for Anomaly Detection).
Focus on dense, accurate technical terms. Pick only the single most relevant project to describe. DO NOT repeat your previous answer."""
        session["detail_mode"] = False  # consume the flag

    # Relax length rules for detail mode
    length_rule = "LENGTH RULE: Answer DIRECTLY first. 1-2 punchy sentences. Max 1 follow-up question."
    strict_length = "STRICT LENGTH: Maximum 2 sentences. Hard stop at 35 words. Never repeat a question already asked in history."
    max_t = 70

    question_instruction = ""
    if is_question:
        state_for_prompt = session.get("state")
        scheduling_append = ""
        if state_for_prompt == "MEETING_SCHEDULING":
            scheduling_append = "\nAfter answering, naturally guide them back to scheduling. e.g. 'Once you're comfortable with the overview, we can continue scheduling that short discussion. Would you like to proceed?'"
        discovery_append = ""
        if state_for_prompt == "DISCOVERY":
            discovery_append = "\n6. Do NOT end with a new or follow-up question. Answer only. The qualification flow resumes on the next turn."

        question_instruction = f"""
REQUEST_MORE_INFO / QUESTION MODE:
The user interrupted to ask a question or request more info.
INSTRUCTION:
1. Answer the request for information directly and helpfully using the context.
2. If industry is Manufacturing, prioritize explaining Quality Anomaly Detection and PPE Compliance Monitoring (reducing manual inspection effort, improving consistency).
3. Do NOT immediately ask for a meeting (unless state is MEETING_SCHEDULING, see below).
4. Do NOT repeat the company introduction.
5. Do NOT repeat the previous pitch.{scheduling_append}{discovery_append}
"""

    discussion_instruction = ""
    if is_discussion:
        state_for_disc = session.get("state")
        if state_for_disc == "DISCOVERY":
            discussion_instruction = """
DISCUSSION MODE:
The user is engaging with your previous explanation.
INSTRUCTION:
1. Acknowledge their insight naturally.
2. Provide ONE additional brief insight or example using retrieved context.
3. Do NOT ask any question. End with a statement only.
4. Max 2 sentences.
"""
        else:
            discussion_instruction = """
DISCUSSION MODE:
The user is engaging with your previous explanation.
INSTRUCTION:
1. Acknowledge their insight naturally.
2. Provide ONE additional brief insight or example.
3. End with ONE relevant follow-up question to explore their specific needs.
4. Do NOT immediately ask for a meeting or mention scheduling.
"""

    if is_detail:
        length_rule = "LENGTH RULE: Give ONE specific technical detail about the most relevant project. Then offer to send more information over email."
        strict_length = "STRICT LENGTH: Maximum 2 sentences. Hard stop at 35 words. End with: 'I can send you more details over email — what's your email address?'"
        max_t = 70

    # DISCOVERY interrupts must never end with a question — the qualification system
    # resumes on the next turn. Override length_rule here because it appears after
    # question_instruction/discussion_instruction in the final prompt and "Max 1 follow-up
    # question" directly contradicts the DISCOVERY prohibition rules above.
    if session.get("state") == "DISCOVERY" and (is_question or is_discussion):
        length_rule = "LENGTH RULE: Answer in 1-2 sentences only. Hard stop. Do NOT end your response with a question."
        strict_length = "STRICT LENGTH: Maximum 2 sentences. 35 words max. Your response MUST NOT contain a question mark (?)."

    follow_up_instruction = ""
    if not is_detail and is_follow_up(message, history) is True:
        follow_up_instruction = """
FOLLOW-UP RULE:
* If the user asks to continue, prioritize introducing a NEW retrieved project, case study, product, industry implementation, or customer use case before providing any summary.
* Never answer a follow-up with generic company descriptions if project-level information exists in the retrieved context.
* Continue the current topic.
* Provide NEW information that was NOT mentioned in the previous assistant response.
* Expand using additional retrieved context.
* Never repeat the previous assistant response verbatim.
* Prefer introducing a different project, use case, capability, industry, feature, or example.
* If the previous response already discussed Project A, continue with Project B rather than restating Project A.
* Do not restart the conversation.
* Do not repeat introductory company information.
* Keep the response concise (maximum 35 words unless detail_mode is active).
"""

    # Build confirmed facts from conversation history
    confirmed_facts = []
    history_text_full = " ".join(h["content"].lower() for h in history if h["role"] == "user")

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

    confirmed_str = "\n".join(f"- {f}" for f in confirmed_facts) if confirmed_facts else "Nothing confirmed yet"

    # Inject extracted qualification signals (persisted across turns)
    qual = session.get("qualification", {})
    if qual:
        qual_lines = [f"- {k.replace('_', ' ').title()}: {v}" for k, v in qual.items()]
        confirmed_str += "\nQUALIFICATION SIGNALS:\n" + "\n".join(qual_lines)

    # Detect if this specific message is a discovery answer so we can override tone
    is_discovery_answer = detect_discovery_response(message) and session.get("state") in ACTIVE_SALES_STATES
    discovery_response_instruction = ""
    if is_discovery_answer:
        discovery_response_instruction = f"""

DISCOVERY RESPONSE MODE:
The user just shared information about their current process, tools, or priorities:
  \"{message}\"

INSTRUCTION:
1. Acknowledge what they said naturally — 1 short sentence only.
   CRITICAL ACKNOWLEDGEMENT RULES:
   - Never repeat, quote, paraphrase, or restate the user's message or statement (e.g., do NOT say "We do manual inspections" or "You do manual inspections").
   - Start your response directly with the acknowledgement.
   - Use ONLY simple, neutral acknowledgement phrases: "Got it.", "That's helpful to know.", "Makes sense.", "Understood."
2. If retrieved context contains a directly relevant E16 AI capability, briefly mention it in 1 sentence. Do NOT invent capabilities. Do NOT speculate about their process.

CRITICAL RULES:
- Do NOT ask any follow-up question here. The next question is provided separately by the system.
- Do NOT determine the next discovery topic. That is decided by the backend.
- Do NOT ask "Have you explored automation?" or any similar exploratory question.
- Do NOT echo, quote, or paraphrase the user's words back.
- Do NOT restart the pitch or give a generic educational explanation.
- Max 2 sentences total (acknowledgement + capability mention only).
"""

    if is_other:
        state = session.get("state", "INTRO")
        slots = session.get("slots", {})
        
        # Determine sub-state
        is_email_collection_substate = False
        if state == "MEETING_SCHEDULING" and slots.get("meeting_format") and not slots.get("email"):
            is_email_collection_substate = True
        is_name_collection_substate = False
        if state == "MEETING_SCHEDULING" and slots.get("email") and not slots.get("contact_name"):
            is_name_collection_substate = True
            
        last_question = ""
        last_bot_response = ""
        for turn in reversed(history):
            if turn["role"] == "agent":
                last_bot_response = turn["content"]
                break
                
        if last_bot_response:
            sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', last_bot_response) if s.strip()]
            for s in reversed(sentences):
                if '?' in s:
                    last_question = s
                    break
                    
        fallback_questions = {
            "INTRO": "Would you be interested in learning more about what we do?",
            "INDUSTRY_COLLECTION": "Just so I can be relevant — what sector does your organization operate in?",
            "INDUSTRY_PITCH": "Does your production line currently perform manual quality inspections?",
            "DISCOVERY": peek_next_discovery_question(session) or "Could you tell me more about your current processes?",
            "MEETING_ASK": "I will arrange our sales to contact you for a meeting and demo arrangements. May I have your email ID?",
            "MEETING_SCHEDULING": "Would an online meeting work for you, or would you prefer to meet in person?",
            "EMAIL_COLLECTION": "What's your email address so we can send the calendar invite?",
            "NAME_COLLECTION": "Could you please spell your full name for the invite?"
        }

        target_question = last_question
        if not target_question:
            if is_name_collection_substate:
                target_question = fallback_questions["NAME_COLLECTION"]
            elif is_email_collection_substate:
                target_question = fallback_questions["EMAIL_COLLECTION"]
            else:
                target_question = fallback_questions.get(state, fallback_questions["INTRO"])

        if is_name_collection_substate:
            state_desc = "NAME_COLLECTION: Repeat the name request. Do not assume a name was provided."
        elif is_email_collection_substate:
            state_desc = "EMAIL_COLLECTION: Repeat the email request. Do not assume an email was provided."
        elif state == "INTRO":
            state_desc = "INTRO: Repeat the existing interest question."
        elif state == "INDUSTRY_COLLECTION":
            state_desc = "INDUSTRY_COLLECTION: Repeat the industry request."
        elif state == "INDUSTRY_PITCH":
            state_desc = "INDUSTRY_PITCH: Repeat the industry qualification question that was just asked."
        elif state == "DISCOVERY":
            state_desc = "DISCOVERY: Repeat the current discovery question. Do not move to the next discovery question."
        elif state == "MEETING_ASK":
            state_desc = "MEETING_ASK: Repeat the meeting request. Do not move to scheduling."
        elif state == "MEETING_SCHEDULING":
            state_desc = "MEETING_SCHEDULING: Repeat the scheduling question. Do not move to email collection."
        else:
            state_desc = f"{state}: Repeat or clarify the current question."

        prompt = f"""You are a conversational AI representative for E16 AI.
Your ONLY goal right now is to gracefully maintain the current state of the conversation without advancing it.
The user said something neutral, ambiguous, or unclassified.

CURRENT STATE: {('NAME_COLLECTION' if is_name_collection_substate else 'EMAIL_COLLECTION') if (is_name_collection_substate or is_email_collection_substate) else state}

CRITICAL OTHER MODE RULES:
* Do NOT advance the conversation.
* Do NOT introduce a new topic.
* Do NOT generate a new discovery question.
* Do NOT generate a new industry qualification question.
* Do NOT generate a new meeting qualification question.
* Do NOT ask open-ended exploratory questions.
* Do NOT ask "tell me more" style questions.
* Do NOT infer information from the user's message.
* Do NOT assume acceptance or rejection.
* Limit your response to 1-2 short sentences.

Examples of FORBIDDEN questions:
* What challenges are you facing?
* What kind of challenges do you face?
* Can you tell me more about that?
* Could you elaborate?
* What are your biggest concerns?
* How does your current process work?

CURRENT QUESTION REUSE RULE:
If a current state question exists:
You MUST repeat or clarify that exact question.
You may rephrase it for clarity.
You MUST NOT replace it with a different question.

Example:
Current question: "Does your production line currently perform manual quality inspections?"
Valid: "Sorry, I didn't catch that. Does your production line currently perform manual quality inspections?"
Valid: "Just to clarify, are inspections currently performed manually on your production line?"
Invalid: "What quality challenges are you facing?"

STATE-SPECIFIC RULE:
{state_desc}

TARGET QUESTION TO REPEAT OR CLARIFY:
"{target_question}"

INSTRUCTION FOR RESPONSE:
1. Acknowledge what they said naturally or clarify that you didn't quite catch their meaning.
2. Repeat or clarify the target question: "{target_question}". Do NOT ask any other question.
3. Keep your response strictly under 35 words.

Use ONLY the context below to answer.
Context: {context}

RECENT CONVERSATION HISTORY:
{history_str}

USER'S CURRENT MESSAGE: {message}
CURRENT SLOTS: {session['slots']}
"""
    else:
        base_prompt = f"{get_system_prompt(session, next_discovery_q=next_discovery_q)}{detail_instruction}{follow_up_instruction}{discovery_response_instruction}{question_instruction}{discussion_instruction}"
        prompt = f"""{base_prompt}

Use ONLY the context below to answer.
Context: {context}

RECENT CONVERSATION HISTORY:
{history_str}

USER'S CURRENT MESSAGE: {message}
CURRENT SLOTS: {session['slots']}
LEAD NAME: {session.get('lead', {}).get('name', 'Unknown')}
LEAD COMPANY: {session.get('lead', {}).get('company', 'Unknown')}
LEAD INDUSTRY: {session.get('lead', {}).get('industry', 'Unknown')}
CONFIRMED FROM CONVERSATION:
{confirmed_str}
RULE: Never ask for information already in CONFIRMED FROM CONVERSATION.
VALUE_PITCHED: {session.get('company_pitch_delivered', False)}
CURRENT STATE: {session.get('state', 'INTRO')}
CRITICAL: Follow only the STATE instruction from the system prompt above. Do not invent your own stage. Never echo back what the user said. Never use third person. Never claim LEAD COMPANY is an existing customer.

CONVERSATION RULE:
- The LAST BOT RESPONSE in history is: '{history[-1]['content'] if history and history[-1]['role'] == 'agent' else 'none'}'
- You are FORBIDDEN from repeating any sentence from that last response.
- You MUST provide new information not already stated in the last 3 turns.
- If the user confirmed something (said yes, agreed, showed interest) — move FORWARD in the conversation, do not repeat the same pitch.
DISCOVERY RULE: Never ask the prospect to design, customize, or explain how E16 AI solutions should work for them — they don't know the product yet. Only ask simple YES/NO business qualification questions.
UNCERTAINTY RULE: If the user said 'maybe', 'not sure', or 'I don't know' — do NOT ask a complex question. Simplify. Ask one easy YES/NO qualification question instead.

{length_rule}
{strict_length}
"""


    # Use higher token limit for non-scheduling states so full pitch can be delivered
    if session.get("state") not in ["MEETING_SCHEDULING", "MEETING_BOOKED", "CLOSED"]:
        max_t = 150  # enough for both products + discovery question

    chat_completion = groq_client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model=GROQ_MODEL,
        temperature=0.6,
        max_tokens=max_t
    )
    
    return chat_completion.choices[0].message.content.strip()


def is_follow_up(message: str, history: List[Dict[str, str]]) -> Union[bool, str]:
    """Detects if a question is likely a follow-up needing context.
    Returns 'detail_request' if the user wants more depth on the last answer,
    True for general follow-ups, or False otherwise.
    """
    if not history:
        return False
        
    msg_lower = message.lower()

    # Check for detail-request patterns first (most specific)
    DETAIL_PATTERNS = [
        # 1. More + [details, depth, info, breakdown, explanation, specific]
        r"\bmore\s+(detail|detaik|detil|detais|depth|info|information|explanation|breakdown|specific)s?\b",
        
        # 2. Detailed + [explanation, breakdown, info, details]
        r"\b(detailed|detaiked)\s+(explanation|breakdown|info|information|detail|detaik)s?\b",
        
        # 3. Explain + [detail, depth, further, more, specific] (allowing words in between)
        r"\bexplain\b.*\b(detail|detaik|detil|detais|depth|further|more|specific)s?\b",
        
        # 4. Elaborate / Expand variations
        r"\b(elaborate|expand)\b",
        
        # 5. Deep dive / Go deeper variations
        r"\bdeep(er)?\s*(dive|look|go|explanation)\b",
        r"\bgo deeper\b",
        
        # 6. Standalone or "in detail"
        r"\bin\s+(detail|detaik|detil|detais|depth)s?\b",
        r"\b(tell me more about that|tell me more|be more specific)\b"
    ]
    for pattern in DETAIL_PATTERNS:
        if re.search(pattern, msg_lower):
            return "detail_request"

    for pattern in FOLLOW_UP_KEYWORDS:
        if re.search(pattern, msg_lower):
            return True
            
    # FIXED: Only very short responses are follow-ups
    if len(message.split()) < 3:
        return True
        
    return False


def resolve_affirmative(last_bot: str) -> str:
    last_lower = last_bot.lower()
    GREETING_SIGNALS = [
        "would you be interested in learning more",
        "interested in learning more about it",
        "build xr and ai solutions for enterprises",
        "would you like to know more",
        "want to learn more",
        "learning more about it",
        "interested in learning",
        # Welcome pitch variants
        "is this a good time to talk",
        "good time to talk",
        "is this a good time to speak",
        "good time to speak",
        "automate operations and improve safety",
        "help enterprises automate",
    ]
    SCHEDULING_SIGNALS = [
        "demo", "set one up", "quick call", "meet", "set it up",
        "schedule", "book", "15 minute", "15-minute", "call you back",
        "someone call", "reach out", "send you more", "connect you",
        "next step", "best next step", "this week"
    ]
    ONLINE_SIGNALS = [
        "online", "preferred city", "location", "city or location",
        "in person", "virtual", "city/location", "meet in person"
    ]
    VERTICAL_SIGNALS = [
        "learn more", "interested in", "tell you about",
        "hear about", "education solution", "manufacturing",
        "healthcare", "enterprise", "would you like to know",
        "shall i explain", "want to know more", "would you like",
        "would you be interested", "interested in learning",
        "does that sound", "does this sound", "relevant to your"
    ]
    SLOT_CONFIRM_SIGNALS = [
        "is that your", "is that correct", "did i get that right",
        "confirm your", "your email", "your name", "your company",
        "got it right", "that correct"
    ]
    if any(kw in last_lower for kw in GREETING_SIGNALS):
        return "ask_industry"
    if any(kw in last_lower for kw in SCHEDULING_SIGNALS):
        return "scheduling"
    if any(kw in last_lower for kw in ONLINE_SIGNALS):
        return "set_online"
    if any(kw in last_lower for kw in SLOT_CONFIRM_SIGNALS):
        return "confirm_slot"
    return "continue"


def is_user_answer(message: str) -> bool:
    msg_lower = message.lower().strip()
    if message.strip().endswith("?"):
        return False
    QUESTION_STARTERS = {
        "what", "how", "why", "when", "where", "who", "which",
        "can", "could", "would", "should", "is", "are", "do", "does",
        "tell", "explain", "give", "show", "describe"
    }
    first_word = msg_lower.split()[0] if msg_lower.split() else ""
    if first_word in QUESTION_STARTERS:
        return False
    if len(message.split()) < 2:
        return False
    return True


# Global helper functions for the maybe handler
def _build_history_str(hist: List[Dict[str, str]]) -> str:
    res_str = ""
    for turn in hist[-5:]:
        res_str += f"{turn['role'].upper()}: {turn['content']}\n"
    return res_str

def _fast_groq_call(sys_prompt: str, max_tokens: int = 60) -> str:
    completion = groq_client.chat.completions.create(
        messages=[{"role": "user", "content": sys_prompt}],
        model=GROQ_MODEL,
        temperature=0.6,
        max_tokens=max_tokens
    )
    return completion.choices[0].message.content.strip()


def get_global_intent(message: str, history: List[Dict[str, str]], state: str) -> str:
    msg_lower = message.lower().strip()

    # 0. CHECK_PRESENCE — user verifying the bot is listening.
    # Repeated greetings ("hello? hello?") fire unconditionally — they are never
    # a first-turn greeting. Bare single "hello?" is gated on history so the
    # very first hello in INTRO still routes to the FAQ greeting path.
    _PRESENCE_ALWAYS = [
        r"^\s*(hello[\?!]+\s*){2,}",           # "hello? hello?" — repeated
        r".+\bhello\s*[\?!]+\s*$",             # "yeah. hello?" — requires context BEFORE hello?
        r"\bare you (still )?there\b",
        r"\bcan you hear me\b",
        r"\bare you (listening|online|available)\b",
        r"\bhello\?.*are you\b",
    ]
    for _p in _PRESENCE_ALWAYS:
        if re.search(_p, msg_lower):
            return "CHECK_PRESENCE"

    if history:
        _PRESENCE_WITH_HISTORY = [
            r"^\s*hello[\?!]+\s*$",            # bare "hello?" mid-call
            r"^\s*(hi[\?!]+|hey[\?!]+)\s*$",   # "hi?" / "hey?"
        ]
        for _p in _PRESENCE_WITH_HISTORY:
            if re.search(_p, msg_lower):
                return "CHECK_PRESENCE"

    # 1. REJECTION — only explicit opt-out language, never bare "no/nope/nah"
    rejection_patterns = [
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
        r"\bwrong number\b",
        r"\bwrong person\b",
        r"\bnot me\b",
        r"\byou have the wrong number\b",
        r"\bplease hang up\b",
        r"\bplease end call\b",
        r"\bend the call\b",
        r"\bend call\b",
        r"\bhang up\b",
        r"\bwe.?re good\b",
        r"\bnot for us\b",
        r"\bnot relevant\b",
        r"\bdon.?t contact us\b",
        r"\bplease stop\b",
    ]
    for pattern in rejection_patterns:
        if re.search(pattern, msg_lower):
            return "REJECTION"

    # 1b. CONTEXT-AWARE BARE NEGATIVES
    # "no / nope / nah / not yet / not currently" should NOT auto-close.
    # Their meaning depends on what the bot just asked.
    _BARE_NEGATIVE = re.compile(
        r"^\s*(no|nope|nah|not really|not yet|not currently|don.?t have one|we don.?t)\s*[\.\!\s]*$",
        re.IGNORECASE
    )
    if _BARE_NEGATIVE.match(msg_lower):
        last_bot = next((h["content"].lower() for h in reversed(history) if h["role"] == "agent"), "")
        _MEETING_Q = [
            "15 minute", "15-minute", "demo", "walkthrough", "quick call",
            "make sense", "would a", "short discussion", "set one up", "book"
        ]
        _DISCOVERY_Q = [
            "do you", "are you", "have you", "does your", "do your",
            "are there", "currently perform", "rely on", "use any", "is ",
            "would you say", "do you currently", "do you have"
        ]
        if any(sig in last_bot for sig in _MEETING_Q):
            return "MEETING_DECLINED"
        elif any(sig in last_bot for sig in _DISCOVERY_Q) or state == "DISCOVERY":
            return "DISCOVERY_RESPONSE"
        else:
            return "REJECTION"  # No discovery/meeting context — treat as opt-out

    # 2. MEETING_REQUEST
    meeting_request_patterns = [
        r"\bbook (a |the )?(call|meeting|demo)\b",
        r"\bschedule (a |the )?(call|meeting|demo)\b",
        r"\bsetup (a |the )?(call|meeting|demo)\b",
        r"\bwant (a |the )?demo\b",
        r"\bwould love (a |the )?demo\b",
        r"\blet's schedule\b",
        r"\blets schedule\b",
        r"\blet's set up a (call|meeting|demo)\b",
        r"\bwhen can we (connect|talk|meet)\b",
        r"\bcan we connect\b",
        r"\bcan we talk next week\b",
        r"\bhow about next week\b",
        r"\bdoes tuesday work\b",
        r"\bat \d+\s*(am|pm) tomorrow\b",
        r"\bconnect to a specialist\b",
        r"\bspeak to a specialist\b",
        r"\barrange (a |the )?(visit|meeting|demo|call)\b",
        r"\bcan (you |we )?arrange\b",
        r"\bcome (down|visit|over)\b",
        r"\bvisit (us|our|the)\b",
        r"\bshow us (the |your )?(system|product|solution|demo)\b",
    ]
    explicit_request = False
    for pattern in meeting_request_patterns:
        if re.search(pattern, msg_lower):
            explicit_request = True
            break
            
    if state == "MEETING_ASK":
        EXPLICIT_DEMO_SIGNALS = {
            "yes", "yeah", "yep", "sure", "ok", "okay", "absolutely", "definitely", "why not", "sounds good", 
            "let's do it", "go ahead", "schedule it", "book a meeting", 
            "i'd be interested", "let's set something up",
            "works", "that works", "works for me", "makes sense", "sounds reasonable", "fine by me", "okay let's do it",
            "online", "virtual", "zoom", "teams", "in person", "remote", "offline", "google meet"
        }
        if len(message.split()) <= 4 and any(s in msg_lower for s in EXPLICIT_DEMO_SIGNALS):
            explicit_request = True

    if explicit_request:
        return "MEETING_REQUEST"

    if state == "MEETING_ASK" and not explicit_request:
        # Pre-filter: qualification statements (business priority, process descriptions) are
        # NOT meeting acceptances — the user is continuing to share context, not answering the
        # meeting question. Skip the LLM call entirely for these messages; detect_discovery_response
        # already has exact patterns for them and is the authoritative gate.
        if detect_discovery_response(message):
            return "DISCOVERY_RESPONSE"

        # Semantic Fallback for Meeting Ask
        last_bot_entry = next((h for h in reversed(history) if h["role"] == "agent"), None)
        if last_bot_entry:
            last_bot_message = last_bot_entry["content"]
            prompt = f"""You are an intent classifier.

Current State: {state}
Assistant Message: {last_bot_message}
User Message: {message}

Classify the user message into exactly one category:
MEETING_ACCEPTED
MEETING_DECLINED
QUESTION
OBJECTION
OTHER

Guidelines:

MEETING_ACCEPTED:
The user EXPLICITLY agrees to the proposed discussion or meeting with a direct affirmative or format preference.
Examples: yes, sure, okay, sounds good, let's do it, works for me, go ahead, that works, fine by me, online, zoom, virtual, in person

MEETING_DECLINED:
The user rejects the meeting.
Examples: no, not interested, not right now, maybe later

QUESTION:
The user asks a question.
Examples: why online?, how does that work?, what would we discuss?

OBJECTION:
The user expresses hesitation or requests more information before committing.
Examples: I need more details first, tell me more before scheduling, not sure yet

OTHER:
The user makes a statement about their business, priorities, or processes without directly answering the meeting question.
Examples: quality control is a top priority, safety is important to us, we do manual inspections, compliance is a challenge

Return only the intent label."""
            fallback_intent = _fast_groq_call(prompt, max_tokens=10)
            logger.info(f"🧠 Semantic Fallback Classifier Output: {fallback_intent}")
            if "MEETING_ACCEPTED" in fallback_intent:
                return "MEETING_REQUEST"
            elif "MEETING_DECLINED" in fallback_intent:
                return "MEETING_DECLINED"
            elif "QUESTION" in fallback_intent:
                return "QUESTION"
            elif "OBJECTION" in fallback_intent:
                return "OBJECTION"

    # 3. QUESTION
    if "?" in message or detect_question_intent(message):
        return "QUESTION"

    # 4. REQUEST_MORE_INFO
    more_info_patterns = [
        r"\bi\s+(want|wanna)\s+to?\s+know\s+about\b",
        r"\btell me about\b",
        r"\bwhat does e16 do\b",
        r"\bwhat (exactly\s+)?does e16 do\b",
        r"\bwhat solutions do you (offer|provide)\b",
        r"\bwhat exactly is e16\b",
        r"\bwho is e16\b",
        r"\bcan you explain your\b",
        r"\bexplain your solutions\b",
        r"\btell me more\b",
        r"\bi want to know more\b",
        r"\bi wanna know more\b",
        r"\bexplain that\b",
        r"\bcan you explain\b",
        r"\bunderstand more\b",
        r"\bmore information first\b",
        r"\bshow me\b",
        r"\bgive me\b",
        r"\bwhat have you\b"
    ]
    for pattern in more_info_patterns:
        if re.search(pattern, msg_lower):
            return "REQUEST_MORE_INFO"

    # 5. FOLLOW_UP_DISCUSSION
    if detect_follow_up_discussion(message, history):
        return "FOLLOW_UP_DISCUSSION"

    # 6. DISCOVERY_RESPONSE
    if detect_discovery_response(message):
        return "DISCOVERY_RESPONSE"

    # For short messages every legitimate intent is already caught by the rule-based checks
    # above.  Semantic scores on short utterances are demonstrably noisy (e.g. "We don't use
    # PPE" → meeting_accepted 0.569).  Skip both semantic sections entirely when < 6 words.
    _short_message = len(message.split()) < 6

    if not _short_message:
        try:
            sem_intent_data = _cached_detect(message)
            sem_intent = sem_intent_data.get("intent")
            sem_conf = sem_intent_data.get("confidence", 0)
            if sem_intent == "schedule_meeting" and sem_conf > 0.8:
                short_affirmative = msg_lower in {"yes", "yeah", "yep", "sure", "ok", "okay", "y"}
                if not short_affirmative or state == "MEETING_ASK":
                    return "MEETING_REQUEST"
            elif sem_intent == "goodbye" and sem_conf > 0.85:
                return "REJECTION"
        except Exception as sem_err:
            logger.error(f"Semantic fallback error: {sem_err}")

    # 7. GREETING — bare greetings that were not caught by CHECK_PRESENCE or Tier 1 FAQ
    _GREETING_WORDS = {"hello", "hi", "hey", "hiya", "howdy", "greetings", "good morning", "good afternoon", "good evening"}
    if msg_lower.strip().rstrip("!.,?") in _GREETING_WORDS:
        return "GREETING"

    # 8. AFFIRMATIVE — short agreement signals that drive state transitions
    _AFFIRMATIVE_WORDS = {
        "yes", "yeah", "yep", "sure", "ok", "okay", "absolutely", "definitely",
        "why not", "y", "sounds good", "sounds great", "sounds interesting",
        "worth exploring", "open to", "let's do it", "go ahead", "works",
        "that works", "works for me", "makes sense", "fine by me",
        "i see", "got it", "right", "alright", "okay let's do it"
    }
    msg_cleaned_for_aff = msg_lower.strip().rstrip("!.,?")
    if msg_cleaned_for_aff in _AFFIRMATIVE_WORDS:
        return "AFFIRMATIVE"
    # Catch multi-word affirmatives — threshold matches Layer 1's < 5 gate so
    # get_global_intent and the AFFIRMATIVE HANDLER always agree on the same messages.
    msg_words_aff = set(re.sub(r'[^\w\s]', '', msg_lower).split())
    if len(msg_words_aff) < 5 and msg_words_aff.intersection({"yes", "yeah", "yep", "sure", "ok", "okay", "absolutely", "definitely", "y"}):
        return "AFFIRMATIVE"
    # Catch longer timing confirmations ("yes it is a good time", "yeah now is fine")
    # that exceed the word-count gate but are unambiguously affirmative.
    _TIMING_CONFIRM = [
        r'^\s*(yes|yeah|yep|sure|okay|ok)\b.{0,30}\b(good time|available|now is fine|works for me|that works)\b',
        r'\bgood time to (talk|speak|chat)\b',
        r'\bnow is (fine|good|okay|great)\b',
    ]
    for _tp in _TIMING_CONFIRM:
        if re.search(_tp, msg_lower):
            return "AFFIRMATIVE"

    # Detect questions in short messages — semantic is skipped for them.
    # Check if ANY word is a question word, not just the first.
    # Catches "yes yeah what is it about?" and "now what is it all about".
    _q_words = {"what", "how", "why", "when", "where", "who", "which",
                "can", "could", "does", "do", "will", "would",
                "tell", "show", "explain"}
    if any(w in _q_words for w in msg_lower.split()):
        return "QUESTION"

    # ── SEMANTIC RESCUE LAYER ────────────────────────────────────────────────
    # Fires ONLY when every rule-based check above has failed (we are about to
    # return OTHER).  The rescue is restricted to active sales states so it does
    # not interfere with the lightweight INTRO / CLOSED flows.
    # It can NEVER override a deterministic result — this block is only reached
    # when the intent is still undecided (implicitly OTHER).
    _RESCUE_STATES = {
        "INDUSTRY_COLLECTION", "INDUSTRY_PITCH",
        "DISCOVERY", "MEETING_ASK", "MEETING_SCHEDULING",
    }
    # Intents that rule-based logic already set — rescue must not touch these.
    # (This block is unreachable for those because we returned early above, but
    # the guard is kept for clarity and future safety.)
    _RESCUE_PROTECTED = {
        "GREETING", "AFFIRMATIVE", "REJECTION", "MEETING_DECLINED",
        "DISCOVERY_RESPONSE", "QUESTION", "REQUEST_MORE_INFO",
        "MEETING_REQUEST", "CHECK_PRESENCE", "FOLLOW_UP_DISCUSSION",
    }
    if state in _RESCUE_STATES and not _short_message:
        try:
            _sem = _cached_detect(message)
            _sem_intent = _sem.get("intent", "other")
            _sem_conf   = _sem.get("confidence", 0.0)

            # --- discovery / fact-sharing → DISCOVERY_RESPONSE ---
            # Use a lower threshold inside INDUSTRY_PITCH/DISCOVERY because the
            # user is clearly answering a qualification question.
            _disc_threshold = 0.70 if state in ("INDUSTRY_PITCH", "DISCOVERY") else 0.78
            if _sem_intent == "discovery" and _sem_conf >= _disc_threshold:
                logger.info(
                    f"🔀 SEMANTIC_RESCUE | semantic=discovery | conf={_sem_conf:.3f} | "
                    f"promoted_to=DISCOVERY_RESPONSE | state={state}"
                )
                return "DISCOVERY_RESPONSE"

            # --- question → QUESTION ---
            if _sem_intent == "question" and _sem_conf >= 0.72:
                logger.info(
                    f"🔀 SEMANTIC_RESCUE | semantic=question | conf={_sem_conf:.3f} | "
                    f"promoted_to=QUESTION | state={state}"
                )
                return "QUESTION"

            # --- meeting acceptance / format preference → MEETING_REQUEST ---
            # Only promote inside MEETING_ASK where the bot has literally just
            # asked for a format preference (online / in-person / zoom …).
            if _sem_intent == "meeting_accepted" and state == "MEETING_ASK" and _sem_conf >= 0.80:
                logger.info(
                    f"🔀 SEMANTIC_RESCUE | semantic=meeting_accepted | conf={_sem_conf:.3f} | "
                    f"promoted_to=MEETING_REQUEST | state={state}"
                )
                return "MEETING_REQUEST"

            # --- explicit schedule intent (high-confidence only) ---
            # Only promote to MEETING_REQUEST in states at or past MEETING_ASK — early states
            # (DISCOVERY, INDUSTRY_PITCH, etc.) handle scheduling via the keyword path in
            # detect_intent, which requires explicit scheduling vocabulary. A bare business
            # priority statement ("Quality control is a top priority") can score 0.82+ cosine
            # similarity against "let's discuss further" and would otherwise skip MEETING_ASK.
            if _sem_intent == "schedule_meeting" and _sem_conf >= 0.82 and state not in (
                "INTRO", "INDUSTRY_COLLECTION", "INDUSTRY_PITCH", "DISCOVERY"
            ):
                logger.info(
                    f"🔀 SEMANTIC_RESCUE | semantic=schedule_meeting | conf={_sem_conf:.3f} | "
                    f"promoted_to=MEETING_REQUEST | state={state}"
                )
                return "MEETING_REQUEST"

            # Rescue evaluated but nothing matched — log and fall through
            logger.info(
                f"⏭️  SEMANTIC_RESCUE_SKIPPED | semantic={_sem_intent} | "
                f"conf={_sem_conf:.3f} | state={state}"
            )
        except Exception as _rescue_err:
            logger.error(f"⚠️ Semantic rescue error: {_rescue_err}")

    return "OTHER"


def _get_response_inner(message: str, session_id: str, vector_store) -> Dict[str, Any]:
    """Router: tries Tier 1 → State Machine → Tier 3 in order."""
    session = session_store.get(session_id)
    logger.info(
        f"🔁 [{session_id}] state={session['state']} | "
        f"qual_score={len(session.get('qualification_signals', []))} | "
        f"slots={session['slots']} | "
        f"qual={session.get('qualification', {})}"
    )
    history = session["history"]
    msg_lower = message.lower().strip()

    # ── GLOBAL INDUSTRY EXTRACTION ─────────────────────────────────────────────
    words_count = len(message.split())
    context_update = False
    
    _INDUSTRY_KEYWORDS = {
        "Manufacturing": ["manufactur", "industrial", "factory", "production line"],
        "Automotive": ["automotive", "auto", "vehicle", "car maker"],
        "Education": ["education", "school", "university", "college", "academic"],
        "Healthcare": ["healthcare", "hospital", "medical", "clinic"],
        "Retail": ["retail", "ecommerce", "e-commerce", "store"],
        "Construction": ["construction", "builder", "contractor"],
        "Textile": ["textile", "apparel", "fabric", "garment"],
        "Leather": ["leather", "tannery", "footwear"],
        "Logistics": ["logistics", "supply chain", "warehouse", "shipping"],
        "IT": ["information technology", "software", "tech", "it services"]
    }
    
    _HIGH_CONF_PATTERN = r"\b(?:work in|we are in|we're in|industry is|sector is)\s+([\w\s]+)\b|\b([\w\s]+)\s+(?:industry|sector)\b"
    
    current_industry = session.get("lead", {}).get("industry", "").strip()
    detected_industry = None
    is_high_conf = False

    # 1. Try high-confidence phrasing
    match = re.search(_HIGH_CONF_PATTERN, msg_lower)
    if match:
        extracted_phrase = (match.group(1) or match.group(2)).strip()
        for ind, keywords in _INDUSTRY_KEYWORDS.items():
            if any(kw in extracted_phrase for kw in keywords):
                detected_industry = ind
                is_high_conf = True
                break

    # 2. Try generic keyword match
    if not detected_industry:
        for ind, keywords in _INDUSTRY_KEYWORDS.items():
            if any(kw in msg_lower for kw in keywords):
                detected_industry = ind
                # If message is short (just answering with industry), treat as high confidence
                if words_count <= 6:
                    is_high_conf = True
                break

    if detected_industry:
        if not current_industry or (is_high_conf and detected_industry != current_industry):
            if "lead" not in session:
                session["lead"] = {}
            session["lead"]["industry"] = detected_industry
            logger.info(f"🌐 Global Industry Extraction: Updated industry to {detected_industry}")
            
            # Only trigger CONTEXT_UPDATE if the message is strictly an industry statement
            all_kws = []
            for kws in _INDUSTRY_KEYWORDS.values():
                all_kws.extend(kws)
            all_kws.sort(key=len, reverse=True)
            kw_pattern = r"(?:" + "|".join(re.escape(kw) for kw in all_kws) + r")[a-z]*"
            prefixes = r"(?:i work in|we are in|we're in|were in|we operate in|our sector is|my industry is|the industry is|industry is|sector is|it is|it's|its|they are in|they're in)"
            strict_pattern = r"^" + prefixes + r"?\s*(?:a|an|the)?\s*" + kw_pattern + r"(?:\s+(?:industry|sector|space|business))?\.?$"
            
            if re.match(strict_pattern, msg_lower):
                context_update = True

    if context_update:
        global_intent = "CONTEXT_UPDATE"
        if session["state"] in ["DISCOVERY", "INDUSTRY_PITCH"]:
            industry = session["lead"]["industry"]
            ack = f"Got it, {industry}. "
            
            # Find the last question asked by the agent
            last_question = ""
            for turn in reversed(history):
                if turn["role"] == "agent":
                    bot_text = turn["content"]
                    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', bot_text) if s.strip()]
                    for s in reversed(sentences):
                        if '?' in s:
                            last_question = s
                            break
                    break
                    
            if not last_question:
                last_question = "Does that align with what you're looking to automate?"
                
            res = ack + last_question
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": res})
            session_store.save(session_id, session)
            logger.info(f"⚡ CONTEXT_UPDATE bypass | STATE={session['state']} | INDUSTRY={industry}")
            return {"response": res, "tier": 1, "streamed": False}
    else:
        # Calculate global intent early to enforce priorities
        global_intent = get_global_intent(message, history, session["state"])

    # ── STRUCTURED ROUTER ENTRY LOG ───────────────────────────────────────────
    logger.info(
        f"📨 ROUTER | MSG={message!r:.80} | INTENT={global_intent} | "
        f"STATE={session['state']} | Q_SIGNALS={session.get('qualification_signals', [])}"
    )

    # Immediate rejection exit across ALL states (Priority 1)
    if global_intent == "REJECTION":
        transition_state(session, "rejection")
        session["finalized"] = True
        wrong_number_keywords = ["wrong number", "wrong person", "not me", "wrong phone"]
        if any(wk in msg_lower for wk in wrong_number_keywords):
            res = "I'm sorry for the inconvenience. I will end the call now. Have a great day."
        else:
            res = "I'm sorry to bother you. Have a great day!"
        history.append({"role": "user", "content": message})
        history.append({"role": "agent", "content": res})
        session_store.save(session_id, session)
        return {"response": res, "tier": 1, "streamed": False}

    # Graceful meeting decline — prospect said "no" to the meeting ask
    if global_intent == "MEETING_DECLINED":
        res = "Understood. If this ever becomes a priority, we'd be happy to reconnect. Have a great day!"
        transition_state(session, "rejection")
        session["finalized"] = True
        history.append({"role": "user", "content": message})
        history.append({"role": "agent", "content": res})
        session_store.save(session_id, session)
        return {"response": res, "tier": 1, "streamed": False}

    # CHECK_PRESENCE — user checking if the bot is still on the line.
    # Resume the last unanswered question without changing state.
    if global_intent == "CHECK_PRESENCE":
        # CHECK_PRESENCE in INTRO → Groq decides: declining → reject, else → pitch
        if session.get("state") == "INTRO" and not session.get("intro_other_fired"):
            _last_bot_cp = next((h["content"] for h in reversed(history) if h["role"] == "agent"), "")
            _refusal_cp = _fast_groq_call(
                f'Sales bot asked: "{_last_bot_cp[-120:]}"\n'
                f'Prospect replied: "{message}"\n'
                f'Is the prospect declining or not interested in continuing? Reply YES or NO only.',
                max_tokens=5
            ).strip().upper()
            logger.info(f"🔍 CHECK_PRESENCE INTRO refusal check | groq={_refusal_cp!r}")
            if _refusal_cp.startswith("Y"):
                transition_state(session, "rejection")
                session["finalized"] = True
                res = "I'm sorry to bother you. Have a great day!"
                history.append({"role": "user", "content": message})
                history.append({"role": "agent", "content": res})
                session_store.save(session_id, session)
                return {"response": res, "tier": 1, "streamed": False}
            else:
                # Not declining → deliver pitch directly
                session["intro_other_fired"] = True
                transition_state(session, "interest_confirmed")
                lead_industry = session.get("lead", {}).get("industry", "")
                if lead_industry:
                    transition_state(session, "industry_provided")
                session["pitch_delivered"] = True
                session["user_question_count"] = 1
                logger.info("📡 CHECK_PRESENCE + Groq NO → delivering pitch")
                _pitch_context = ""
                try:
                    _pitch_docs = vector_store.similarity_search(
                        f"{lead_industry} PPE safety compliance anomaly detection", k=2)
                    _pitch_context = "\n".join(d.page_content[:400] for d in _pitch_docs)
                except Exception:
                    pass
                _pitch_res = get_groq_response_with_state(
                    "yes", _pitch_context, session,
                    is_question=False, is_discussion=False, is_other=False
                )
                history.append({"role": "user", "content": message})
                history.append({"role": "agent", "content": _pitch_res})
                session_store.save(session_id, session)
                return {"response": _pitch_res, "tier": 3, "streamed": False}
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
                    res = "Hi! I am AI Sales assistant from E16 AI. Is this a good time to speak?"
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
            res = "Hi! I am AI Sales Assistant speaking from E16 AI. Is this a good time to speak?"
            logger.info("📡 GREETING-in-INTRO handled (no history) | delivering welcome pitch")
        history.append({"role": "user", "content": message})
        history.append({"role": "agent", "content": res})
        session_store.save(session_id, session)
        return {"response": res, "tier": 1, "streamed": False}

    # QUESTION in INTRO state — user asks something before confirming availability.
    # Uses a separate intro_question_count (not user_question_count) so INTRO
    # questions don't eat into the post-INTRO disclosure limit.
    # After 2 INTRO questions → treat as interested, move to INDUSTRY_PITCH.
    # If message also contains an affirmative ("yes what is this about") → move immediately.
    if global_intent in ("QUESTION", "REQUEST_MORE_INFO") and session.get("state") == "INTRO":
        _intro_context = (
            "E16 AI builds two core AI products for enterprises:\n"
            "1. AI-Powered PPE Safety Compliance & Workplace Hazard Detection System — uses computer vision to detect "
            "PPE non-compliance in real-time, preventing workplace accidents and injuries.\n"
            "2. AI-Powered Quality Defective Parts Anomaly Detection & Intelligent Part Verification System — detects "
            "defective parts on production lines in real-time, reducing waste and improving product quality.\n"
            "These solutions are deployed in manufacturing, automotive, leather, and industrial sectors."
        )
        _affirmative_words = {"yes", "yeah", "yep", "sure", "okay", "ok", "absolutely", "definitely"}
        _has_affirmative = any(w in _affirmative_words for w in msg_lower.split())

        # Increment INTRO-specific counter (separate from post-INTRO user_question_count)
        _intro_q_count = session.get("intro_question_count", 0) + 1
        session["intro_question_count"] = _intro_q_count
        logger.info(f"📡 INTRO question count: {_intro_q_count}")

        _move_forward = _has_affirmative or _intro_q_count >= 1

        # Off-topic questions in INTRO → email ask, never hallucinate
        _INTRO_OFFTOPIC = {"located", "location", "headquarter", "office", "founded",
                           "employees", "based", "country", "region", "founder"}
        if any(w in msg_lower for w in _INTRO_OFFTOPIC):
            res = "I'm sorry — I'm just an AI assistant. I will arrange our sales team to contact you for a meeting. May I have your email ID?"
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": res})
            session_store.save(session_id, session)
            return {"response": res, "tier": 1, "streamed": False}

        if _move_forward:
            transition_state(session, "interest_confirmed")
            lead_industry = session.get("lead", {}).get("industry", "")
            if lead_industry:
                transition_state(session, "industry_provided")
            logger.info(f"📡 QUESTION-in-INTRO → moving to {session['state']} (affirmative={_has_affirmative}, intro_q={_intro_q_count})")
            _prompt = (
                f"You are AI Sales Assistant for E16 AI.\n"
                f"E16 AI's products:\n{_intro_context}\n\n"
                f"Prospect asked: \"{message}\"\n"
                f"Answer in 1–2 sentences using ONLY the products above. Never mention XR, VR, AR, or Spatial AI. "
                f"End with exactly: 'Are there manual processes on your team you'd like to automate or improve?'\n"
                f"Rules: be warm, direct, max 35 words."
            )
        else:
            _prompt = (
                f"You are AI Sales Assistant for E16 AI.\n"
                f"E16 AI's products:\n{_intro_context}\n\n"
                f"Prospect asked: \"{message}\"\n"
                f"Answer in 1–2 sentences using ONLY the products above. Never mention XR, VR, AR, or Spatial AI. "
                f"End with: \"Is this a good time to speak?\"\n"
                f"Rules: be warm, direct, max 35 words."
            )
        res = _fast_groq_call(_prompt, max_tokens=80)
        logger.info("📡 QUESTION-in-INTRO handled | answered then re-asked availability")
        history.append({"role": "user", "content": message})
        history.append({"role": "agent", "content": res})
        session_store.save(session_id, session)
        return {"response": res, "tier": 2, "streamed": False}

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

    # Track user question count (post-INTRO only)
    # Count=1 → answer + push to MEETING_ASK (demo ask)
    # Count=2 → AI disclosure + ask for email
    _DISCLOSURE_MSG = (
        "I'm sorry — I'm just an AI assistant."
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
        history.append({"role": "agent", "content": res})
        session_store.save(session_id, session)
        return {"response": res, "tier": 3, "streamed": False}

    # 0. FAST-PATH: Tier 1 regex BEFORE expensive intent detection
    # Only when NOT in scheduling states (scheduling needs detect_intent for slot-aware goodbyes)
    # EXCEPTION: if user is in MEETING_ASK and already asked 1 question, return disclosure
    # instead of FAQ so the count fires consistently regardless of Groq classifier output.
    if session["state"] == "MEETING_ASK" and session.get("user_question_count", 0) >= 3:
        _DISCLOSURE_EARLY = (
            "I'm sorry — I'm just an AI assistant and can only cover so much about our "
            "AI (Artificial Intelligence)-Powered PPE (Personal Protective Equipment) Safety Compliance & Workplace Hazard Detection System and our "
            "AI (Artificial Intelligence)-Powered Quality Defective Parts Anomaly Detection & Intelligent Part Verification System. "
            "Could I get your email address so our team can reach out to you directly?"
        )
        history.append({"role": "user", "content": message})
        history.append({"role": "agent", "content": _DISCLOSURE_EARLY})
        session_store.save(session_id, session)
        return {"response": _DISCLOSURE_EARLY, "tier": 1, "streamed": False}

    if session["state"] not in ["MEETING_SCHEDULING", "MEETING_BOOKED"]:
        early_regex_hit = match_regex(message)
        if early_regex_hit:
            # Handle rejection sentinels
            if early_regex_hit in ("WRONG_NUMBER_END", "NOT_INTERESTED_END"):
                response_text = "I'm sorry for the inconvenience. I will end the call now. Have a great day."
                transition_state(session, "rejection")
                session["finalized"] = True
                history.append({"role": "user", "content": message})
                history.append({"role": "agent", "content": response_text})
                return {"response": response_text, "tier": 1, "streamed": False}
            # Normal FAQ / greeting response — return instantly
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": early_regex_hit})
            if session.get("pending_scheduling"):
                transition_state(session, "meeting_accepted")
                session["pending_scheduling"] = False
                session_store.save(session_id, session)
            return {"response": early_regex_hit, "tier": 1, "streamed": False}

    # 1. DYNAMIC STATE DETECTION
    intent_data = detect_intent(message, history, session["state"])
    intent = intent_data.get("intent")
    confidence = intent_data.get("confidence", 0)

    if intent == "schedule_meeting" and confidence >= 0.85:
        if session["state"] not in ["MEETING_ASK", "MEETING_SCHEDULING", "MEETING_BOOKED"]:
            if session.get("pending_scheduling"):
                logger.info("📅 Scheduling intent deferred — compound intent detected")
            else:
                logger.info("📅 Scheduling intent detected — switching state")
                transition_state(session, "meeting_accepted")

    # 2. DETERMINISTIC SLOT EXTRACTION (Only during scheduling)
    # Skip when the user is asking a question — e.g. "Why online meeting?" contains
    # the word "online" and would incorrectly set meeting_format=Online.
    # If user gives email directly in MEETING_ASK (replying to "May I have your email ID?"),
    # collect it and move to MEETING_SCHEDULING without needing explicit meeting confirmation.
    if session["state"] == "MEETING_ASK" and not is_question:
        _email_match = re.search(r'[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}', message)
        if _email_match:
            session["slots"]["email"] = _email_match.group(0)
            session["slots"]["email_confirmed"] = True
            session["slots"]["meeting_format"] = "Online"
            session["meeting_confirmed"] = True
            session["state"] = "MEETING_SCHEDULING"
            _spelled = " - ".join("at" if c == "@" else "dot" if c == "." else c for c in _email_match.group(0))
            _confirm = f"Got it. Spelling your email: {_spelled}."
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": _confirm})
            session_store.save(session_id, session)
            logger.info(f"📧 Email in MEETING_ASK → early return | {_email_match.group(0)}")
            return {"response": _confirm, "tier": 1, "streamed": False}


    if (session["state"] in ["MEETING_SCHEDULING", "MEETING_BOOKED"] or session.get("pending_scheduling")) \
            and not is_question:
        logger.info("🎯 Running deterministic slot extraction")
        just_transitioned = (initial_state not in ["MEETING_SCHEDULING", "MEETING_BOOKED"])
        session["slots"] = extract_slots(message, session["slots"], force_disable_fallbacks=just_transitioned)

        # If bot already asked for email and regex still didn't capture it, accept the
        # raw utterance — e.g. "e16ai.com", "ruhan at e16" spoken forms.
        # This prevents the bot looping on email requests which frustrates users.
        if (session["state"] == "MEETING_SCHEDULING"
                and not session["slots"].get("email")
                and not just_transitioned):
            last_bot = next((h["content"].lower() for h in reversed(history) if h["role"] == "agent"), "")
            if any(kw in last_bot for kw in ["email", "e-mail", "mail", "invite", "calendar"]):
                cleaned = message.strip().strip(".,!?")
                _not_email = {"yes", "yeah", "yep", "no", "nope", "okay", "ok", "sure", "hmm", "uh"}
                if cleaned and cleaned.lower() not in _not_email and ("@" in cleaned or " at " in cleaned or "at gmail" in cleaned or "at yahoo" in cleaned):
                    session["slots"]["email"] = cleaned
                    logger.info(f"📧 Email accepted as-is (voice): {cleaned}")

        session_store.save(session_id, session)

        PIVOT_PHRASES = ["explain", "projects", "tell me", "know more", "first", "before", "atleast", "show me", "what have you", "previous work"]
        if any(phrase in msg_lower for phrase in PIVOT_PHRASES) and session["state"] == "MEETING_SCHEDULING":
            logger.info("🔍 Explicit discovery pivot detected")
            transition_state(session, "reset_to_discovery")
            session["pending_scheduling"] = True

        if intent == "goodbye":
            transition_state(session, "rejection")
            session["finalized"] = True
            if session["slots"].get("name") and session["slots"].get("email"):
                res = "You're very welcome! Looking forward to our meeting. Have a wonderful day!"
            else:
                res = "No problem at all! Have a wonderful day, and feel free to reach out anytime."
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": res})
            return {"response": res, "tier": 1, "streamed": False}

    # 3. IF CLOSED, STAY CLOSED
    if session["state"] == "CLOSED":
        res = "Have a great day! Feel free to reach out if you have more questions later."
        return {"response": res, "tier": 1, "streamed": False}

    # 4. Tier 1 — regex (fallback for non-scheduling states only;
    #    during scheduling, goodbye/thanks are handled by the slot-aware logic above)
    if session["state"] not in ["MEETING_SCHEDULING", "MEETING_BOOKED"]:
        regex_hit = match_regex(message)
        if regex_hit:
            # Handle rejection sentinel answers
            if regex_hit == "WRONG_NUMBER_END" or regex_hit == "NOT_INTERESTED_END":
                # End the call politely
                response_text = "I’m sorry for the inconvenience. I will end the call now. Have a great day."
                transition_state(session, "rejection")
                session["finalized"] = True
                history.append({"role": "user", "content": message})
                history.append({"role": "agent", "content": response_text})
                return {"response": response_text, "tier": 1, "streamed": False}
            # Normal FAQ response
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": regex_hit})
            if session.get("pending_scheduling"):
                transition_state(session, "meeting_accepted")
                session["pending_scheduling"] = False
                session_store.save(session_id, session)
            return {"response": regex_hit, "tier": 1, "streamed": False}


    # 6. Check for Follow-up / Detail Request
    follow_up_result = is_follow_up(message, history)
    if follow_up_result == "detail_request":
        logger.info("🔬 Detail request detected")
        session["detail_depth"] = session.get("detail_depth", 0) + 1
        session_store.save(session_id, session)
        if session["detail_depth"] >= 2:
            res = "For a full walkthrough of what we've done, a quick demo would be the best way — want me to set one up?"
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": res})
            if session["state"] == "DISCOVERY":
                transition_state(session, "qualified_lead")  # → MEETING_ASK; user hasn't confirmed yet
            session_store.save(session_id, session)
            return {"response": res, "tier": 1, "streamed": False}
        # Otherwise fall through to Tier 3 with enriched system prompt (handled in get_groq_response_with_state)
        session["detail_mode"] = True
        session_store.save(session_id, session)
        logger.info("🔄 Detail request — routing to Tier 3 with expanded context")
    elif follow_up_result:
        logger.info("🔄 Follow-up detected — routing to Tier 3")
    else:
        # If it's a completely new question (not a follow-up and not a detail request), reset detail_depth
        session["detail_depth"] = 0
        session_store.save(session_id, session)

    if is_other:
        logger.info("⚡ OTHER intent — skipping Tier 2 and qualification scoring")
    elif session["state"] == "MEETING_SCHEDULING" or (confidence > 0.7 and intent != "other"):
        logger.info(f"⚡ High-intent ({intent}) or Scheduling state — skipping Tier 2")
    elif (session["state"] in ACTIVE_SALES_STATES or session["state"] == "INDUSTRY_COLLECTION") and detect_discovery_response(message):
        logger.info("🔍 DISCOVERY_RESPONSE detected — bypassing Tier 2, routing to Tier 3")
        extract_qualification_signals(message, session)  # persist structured qual data
        score = score_qualification(message, session)
        if score >= MIN_SIGNALS_FOR_MEETING and session["state"] == "DISCOVERY":
            transition_state(session, "qualified_lead")
            logger.info(
                f"🚀 DISCOVERY → MEETING_ASK (qualification score: {score} >= {MIN_SIGNALS_FOR_MEETING})"
            )
    else:
        # 7. Tier 2 — direct Chroma retrieval
        # Skip if is_question — universal interrupt handles questions with hardcoded PPE context
        direct_hit = None if is_question else try_direct_retrieval(message, vector_store, session)
        if direct_hit:
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": direct_hit})
            if session.get("pending_scheduling") and session["state"] == "DISCOVERY":
                transition_state(session, "meeting_accepted")
                session["pending_scheduling"] = False
                session_store.save(session_id, session)
            return {"response": direct_hit, "tier": 2, "streamed": False}

    # is_question and is_discussion are set early at the start of get_response using get_global_intent

    # 8. STATE TRANSITIONS — driven entirely by code, never by LLM
    AFFIRMATIVE_SIGNALS = {
        "yes", "yeah", "yep", "absolutely", "definitely", "sure",
        "sounds good", "sounds great", "sounds interesting", "worth exploring", "open to"
    }

    state_before = session["state"]
    current_state_handler = "None"
    transition_rule_matched = "None"
    transition_rule_skipped_reason = "None"

    # INTRO + OTHER: regex missed it — run a quick Groq check for natural rejections
    # ("no way", "not now", "I don't want this", etc.) before falling to Tier 3 clarification.
    if is_other and session.get("state") == "INTRO":
        # If message contains @, it's an email — capture before refusal check
        if "@" in message:
            _em = re.search(r'[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}', message)
            if _em:
                session["slots"]["email"] = _em.group(0)
                session["state"] = "MEETING_SCHEDULING"
                session["meeting_confirmed"] = True
                session["slots"]["meeting_format"] = "Online"
                _spelled = " - ".join("at" if c == "@" else "dot" if c == "." else c for c in _em.group(0))
                res = f"Got it. Spelling your email: {_spelled}. Is that correct?"
                history.append({"role": "user", "content": message})
                history.append({"role": "agent", "content": res})
                session_store.save(session_id, session)
                return {"response": res, "tier": 1, "streamed": False}
        # First unintelligible in INTRO → treat as presence, deliver pitch (before refusal check)
        if not session.get("intro_other_fired"):
            session["intro_other_fired"] = True
            transition_state(session, "interest_confirmed")
            lead_industry = session.get("lead", {}).get("industry", "")
            if lead_industry:
                transition_state(session, "industry_provided")
            session_store.save(session_id, session)
            logger.info("🔄 INTRO OTHER (first) — treating as presence → pitch")
            return _get_response_inner(message, session_id, vector_store)
        _last_bot = next((h["content"] for h in reversed(history) if h["role"] == "agent"), "")
        _refusal = _fast_groq_call(
            f'Sales bot asked: "{_last_bot[-120:]}"\n'
            f'Prospect replied: "{message}"\n'
            f'Is the prospect declining or not interested in continuing? Reply YES or NO only.',
            max_tokens=5
        ).strip().upper()
        logger.info(f"🔍 INTRO refusal check | msg={message!r} | groq={_refusal!r}")
        if _refusal.startswith("Y"):
            logger.info("🚫 INTRO OTHER — Groq detected refusal → treating as REJECTION")
            transition_state(session, "rejection")
            session["finalized"] = True
            res = "I'm sorry to bother you. Have a great day!"
        else:
            logger.info("🔄 INTRO OTHER — unclear → email ask")
            res = "I'm sorry — I'm just an AI assistant. I will arrange our sales team to contact you for a meeting. May I have your email ID?"
        history.append({"role": "user", "content": message})
        history.append({"role": "agent", "content": res})
        session_store.save(session_id, session)
        return {"response": res, "tier": 1, "streamed": False}

    if is_other:
        current_state_handler = "is_other handler"
        transition_rule_skipped_reason = "OTHER intent holds state"
        logger.info(f"❓ OTHER — state held at {state_before}")
        # In active sales states, track ALL OTHER responses for disconnect count
        if state_before in ("INDUSTRY_PITCH", "DISCOVERY", "MEETING_ASK"):
            _email_ask_count = session.get("email_ask_count", 0) + 1
            session["email_ask_count"] = _email_ask_count
            if _email_ask_count > 1:
                logger.info(f"📵 Email ask count={_email_ask_count} → disconnecting call")
                session["finalized"] = True
                history.append({"role": "user", "content": message})
                history.append({"role": "agent", "content": "Have a great day!"})
                session_store.save(session_id, session)
                return {"response": "Have a great day!", "tier": 1, "streamed": False, "end_call": True}
            # Pitch not delivered yet → let Tier 3 deliver it
            if not session.get("pitch_delivered", False):
                pass  # fall through to Tier 3 for pitch
            else:
                _other_res = "I'm sorry — I'm just an AI assistant. I will arrange our sales team to contact you for a meeting. May I have your email ID?"
                history.append({"role": "user", "content": message})
                history.append({"role": "agent", "content": _other_res})
                session_store.save(session_id, session)
                return {"response": _other_res, "tier": 1, "streamed": False}
    elif is_question:
        current_state_handler = "is_question handler"
        transition_rule_skipped_reason = "QUESTION intent holds state"
        logger.info(f"❓ QUESTION — state held at {state_before}")
    elif is_discussion:
        current_state_handler = "is_discussion handler"
        if state_before in ["MEETING_SCHEDULING", "MEETING_ASK"]:
            transition_state(session, "reset_to_discovery")
            session["pending_scheduling"] = False
            transition_rule_matched = "reset_to_discovery"
            logger.info(f"🗣️ FOLLOW_UP_DISCUSSION | Downgrading state from {state_before} to DISCOVERY")
        else:
            transition_rule_skipped_reason = "Discussion on current state does not reset"
            logger.info(f"🗣️ FOLLOW_UP_DISCUSSION | state = {state_before} (No downgrade needed)")
    else:
        state_now = session["state"]
        current_state_handler = f"{state_now} handler"

        if state_now == "INTRO":
            if any(s in msg_lower for s in AFFIRMATIVE_SIGNALS):
                transition_state(session, "interest_confirmed")  # INTRO → INDUSTRY_COLLECTION
                transition_rule_matched = "interest_confirmed"
                logger.info("🚀 INTRO → INDUSTRY_COLLECTION")
            else:
                transition_rule_skipped_reason = "No affirmative signal detected in INTRO state"
        elif state_now == "INDUSTRY_COLLECTION":
            # Industry was already extracted at the top of get_response() — fire the transition
            if session.get("lead", {}).get("industry", "").strip():
                transition_state(session, "industry_provided")  # INDUSTRY_COLLECTION → INDUSTRY_PITCH
                transition_rule_matched = "industry_provided"
                logger.info(f"🚀 INDUSTRY_COLLECTION → INDUSTRY_PITCH (industry: {session['lead']['industry']})")
            else:
                transition_rule_skipped_reason = "No industry found in session lead context"
        elif state_now == "INDUSTRY_PITCH":
            # Explicit negatives ("we don't use X", "we don't have", "not applicable") mean
            # the user rejected the pitched solution — hold state so the LLM can pivot.
            _PITCH_NEGATIVES = {
                "don't use", "dont use", "we don't", "we dont",
                "not applicable", "doesn't apply", "we have no",
                "we do not", "no we", "never used", "not relevant",
            }
            _is_negative_pitch = any(neg in msg_lower for neg in _PITCH_NEGATIVES)

            if not _is_negative_pitch and (
                global_intent in ("AFFIRMATIVE", "DISCOVERY_RESPONSE")
                or any(s in msg_lower for s in AFFIRMATIVE_SIGNALS)
            ):
                # Capture the qualification signal from the INDUSTRY_PITCH yes/no question
                # before entering DISCOVERY so the first question isn't a repeat.
                score_qualification(message, session)
                transition_state(session, "positive_response")  # INDUSTRY_PITCH → DISCOVERY
                transition_rule_matched = "positive_response"
                logger.info("🚀 INDUSTRY_PITCH → DISCOVERY")
            else:
                if _is_negative_pitch:
                    transition_rule_skipped_reason = "Negative response to pitch — holding INDUSTRY_PITCH for pivot"
                else:
                    transition_rule_skipped_reason = "No affirmative or discovery signal in INDUSTRY_PITCH state"
        elif state_now == "DISCOVERY":
            score = score_qualification(message, session)
            if score >= MIN_SIGNALS_FOR_MEETING:
                transition_state(session, "qualified_lead")
                transition_rule_matched = "qualified_lead"
                logger.info(f"🚀 DISCOVERY → MEETING_ASK (qualification score: {score})")
            else:
                transition_rule_skipped_reason = f"Qualification score ({score}) below threshold"
        elif state_now == "MEETING_ASK":
            EXPLICIT_DEMO_SIGNALS = {
                "yes", "yeah", "sure", "absolutely", "ok", "okay", "sounds good",
                "let's do it", "go ahead", "why not", "schedule it", "book a meeting",
                "i'd be interested", "let's set something up",
                "works", "that works", "works for me", "makes sense", "sounds reasonable", "fine by me", "okay let's do it",
                "online", "virtual", "zoom", "teams", "in person", "remote", "offline", "google meet"
            }
            last_bot_entry = next((h for h in reversed(history) if h["role"] == "agent"), None)
            last_bot = last_bot_entry["content"].lower() if last_bot_entry else ""
            bot_asked_for_meeting = any(kw in last_bot for kw in ["demo", "walkthrough", "15 minute", "meeting", "call", "schedule"])
            is_short_yes = len(message.split()) <= 4 and any(s in msg_lower for s in EXPLICIT_DEMO_SIGNALS)

            if bot_asked_for_meeting and is_short_yes:
                session["meeting_confirmed"] = True
                transition_state(session, "meeting_accepted")
                transition_rule_matched = "meeting_accepted"
                logger.info("🚀 MEETING_ASK → MEETING_SCHEDULING (meeting_confirmed=True)")
            elif not bot_asked_for_meeting:
                transition_rule_skipped_reason = "Bot did not ask for a meeting yet"
                logger.info("⚠️ MEETING_ASK — bot hasn't asked for demo yet, staying")
            elif intent == "not_interested" or "no" in msg_lower.split():
                transition_state(session, "rejection")
                transition_rule_matched = "rejection"
                logger.info("🔒 MEETING_ASK → CLOSED (rejected)")
            else:
                transition_rule_skipped_reason = "No matching transition rule in MEETING_ASK state"
        else:
            transition_rule_skipped_reason = f"No transition rule defined for state {state_now}"

    logger.info(
        f"🎯 STATE_TRANSITION_DIAGNOSTICS | "
        f"STATE_BEFORE={state_before} | "
        f"INTENT={global_intent} | "
        f"STATE_AFTER={session['state']} | "
        f"CURRENT_STATE_HANDLER={current_state_handler} | "
        f"TRANSITION_RULE_MATCHED={transition_rule_matched} | "
        f"TRANSITION_RULE_SKIPPED_REASON={transition_rule_skipped_reason}"
    )

    session_store.save(session_id, session)

    # 9. Tier 3 — LLM (with state context)
    context = ""
    try:
        # During scheduling, skip Chroma entirely — LLM only needs slot state, not project knowledge
        if session["state"] in ["MEETING_SCHEDULING", "MEETING_BOOKED"] and not is_question and not is_discussion:
            context = "No external context needed. Focus only on confirming and collecting the user's scheduling details from CURRENT SLOTS."
        else:
            search_query = message
            if history:
                search_query = f"{history[-1]['content']} {message}"
            # Check if industry has been confirmed in history
            INDUSTRY_KEYWORDS = [
                "manufacturing", "education", "healthcare", "retail", "logistics",
                "construction", "mining", "energy", "automotive", "finance",
                "enterprise", "industrial"
            ]
            lead_industry = session.get("lead", {}).get("industry", "").strip()
            history_text = " ".join(h["content"].lower() for h in history if h["role"] == "user") + " " + message.lower()
            industry_confirmed = bool(lead_industry) or any(kw in history_text for kw in INDUSTRY_KEYWORDS)

            if not industry_confirmed and not session.get("detail_mode"):
                context = "No industry confirmed yet. Do NOT discuss specific projects like quality inspection, safety compliance, or Eduverse. Pitch E16 AI at a high level (general value proposition: AI and XR solutions to automate workflows, improve operational efficiency, and reduce manual effort) and ask: 'Just so I can be relevant, what sector does your organization operate in?'"
            else:
                if lead_industry:
                    # Always bias retrieval toward PPE and Anomaly Detection — core products
                    search_query = f"{lead_industry} PPE safety compliance anomaly detection defective parts {message}"
                try:
                    # Use tighter retrieval in later stages (industry pitch / discovery)
                    k_val = 2 if session.get("state") in ["INDUSTRY_PITCH", "DISCOVERY", "MEETING_ASK"] else 4
                    docs = vector_store.similarity_search(search_query, k=k_val)
                    context = "\n".join(doc.page_content[:400] for doc in docs)
                except Exception as search_err:
                    logger.error(f"⚠️ Vector search failed: {search_err}")
                    context = "E16 AI specializes in AR, VR, Mixed Reality and Spatial AI solutions for enterprise and education."
        
        # (User question count handled earlier in the flow)

        # ── QUESTION INTERRUPT during MEETING_SCHEDULING ─────────────────────
        # Intent-first: if the user asks a question while we're collecting slots,
        # answer it first, then explicitly re-ask the pending scheduling question.
        # This block fires BEFORE the deterministic fast-path so the fast-path
        # never silently swallows an interrupting question.
        if is_question and session["state"] == "MEETING_SCHEDULING":
            slots = session["slots"]
            if not slots.get("meeting_format"):
                slots["meeting_format"] = "Online"
                resume_q = "What's your email address so we can send the calendar invite?"
            elif not slots.get("email"):
                resume_q = "What email should we send the calendar invite to?"
            elif not slots.get("contact_name"):
                resume_q = "Could you please spell your full name for the invite?"
            else:
                resume_q = "Shall I go ahead and confirm the booking?"

            lead_industry = session.get("lead", {}).get("industry", "your sector")
            _interrupt_prompt = (
                f"You are Ai sales assistant, a senior solutions consultant from E16 AI.\n"
                f"The lead is in the {lead_industry} sector. Use this retrieved context to answer their question:\n"
                f"\"\"\"\n{context}\n\"\"\"\n\n"
                f"The prospect is scheduling a meeting and just asked: \"{message}\"\n"
                f"Answer their question warmly using ONLY the retrieved context above. If the context does not contain the answer, say: 'Our team will share those details when they reach out to you.'\n"
                f"Never invent facts, locations, or statistics not in the context above. Never mention XR, VR, AR.\n"
                f"Then, without asking for extra detail, say: \"{resume_q}\"\n"
                f"Rules: max 2 sentences. Do NOT ask for personal details except email id. Never echo or repeat the user's question verbatim."
            )
            res = _fast_groq_call(_interrupt_prompt, max_tokens=80)
            logger.info(
                f"❓ QUESTION interrupt during MEETING_SCHEDULING | "
                f"resume_q={resume_q!r}"
            )
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": res})
            session_store.save(session_id, session)
            return {"response": res, "tier": 3, "streamed": False}

        # ── UNIVERSAL QUESTION INTERRUPT — all remaining states ──────────────
        # State stays unchanged. Answer question with RAG, then re-ask last pending Q.
        # Does NOT use state system prompt — avoids conflict where state overrides answer.
        if is_question and session["state"] in ("DISCOVERY", "INDUSTRY_PITCH", "MEETING_ASK"):
            lead_industry = session.get("lead", {}).get("industry", "your sector")
            # Pick ONE product context based on question keywords — prevents Groq listing both and truncating
            if any(w in msg_lower for w in {"quality", "defect", "parts", "production", "waste", "inspection", "anomaly"}):
                _qcontext = (
                    "E16 AI's AI-Powered Quality Defective Parts Anomaly Detection & Intelligent Part Verification System "
                    "detects defective parts on production lines in real-time, reducing waste and improving product quality."
                )
            else:
                _qcontext = (
                    "E16 AI's AI-Powered PPE (Personal Protective Equipment) Safety Compliance & Workplace Hazard Detection System "
                    "uses computer vision to detect PPE non-compliance in real-time, preventing workplace accidents and injuries."
                )
            # Keyword check for off-topic and metric questions → disclosure immediately, no Groq.
            _DISCLOSURE_WORDS = {
                # Company info
                "located", "location", "headquarter", "office", "founded", "founder",
                "employees", "staff", "team size", "investors", "funding", "revenue",
                "clients", "customers", "countries", "regions",
                # Metrics that require inventing numbers
                "accuracy", "percent", "precision", "recall", "uptime",
                "benchmark", "success rate", "detection rate", "false positive"
            }
            if any(w in msg_lower for w in _DISCLOSURE_WORDS):
                logger.info(f"🔢 Off-topic/metric keyword detected → disclosure | msg={message!r}")
                res = _DISCLOSURE_MSG
                history.append({"role": "user", "content": message})
                history.append({"role": "agent", "content": res})
                session_store.save(session_id, session)
                return {"response": res, "tier": 1, "streamed": False}

            if session["state"] == "MEETING_ASK":
                _resume_q = "I will arrange our sales to contact you for a meeting and demo arrangements. May I have your email ID?"
            else:
                _last_bot = next((h["content"] for h in reversed(history) if h["role"] == "agent"), "")
                # Extract only the last sentence ending with "?" not entire message
                _sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', _last_bot) if s.strip()]
                _last_q = next((s for s in reversed(_sentences) if s.endswith("?")), "")
                _resume_q = _last_q if _last_q else "Are there manual processes on your team you'd like to automate or improve?"
            _qprompt = (
                f"You are an AI Sales Assistant for E16 AI.\n"
                f"Industry: {lead_industry}.\n"
                f"E16 AI's products:\n{_qcontext}\n\n"
                f"Prospect asked: \"{message}\"\n"
                f"Answer in 1-2 sentences using ONLY the products above. Never mention XR, VR, AR, or Spatial AI.\n"
                f"If the question is NOT about PPE safety or quality defect detection, reply with exactly: "
                f"\"I'm sorry — I'm just an AI assistant. I will arrange our sales team to contact you for a meeting. May I have your email ID?\"\n"
                f"Otherwise end with: \"{_resume_q}\"\n"
                f"Rules: max 40 words total. No lists. Never invent facts, locations, or statistics."
            )
            res = _fast_groq_call(_qprompt, max_tokens=80)
            # Guarantee _resume_q always appears — Groq sometimes drops it due to token limits
            if _resume_q not in res and "email" not in res.lower():
                res = res.rstrip().rstrip("(").rstrip() + "\n\n" + _resume_q
            logger.info(f"❓ Universal question interrupt | state={session['state']} | resume={_resume_q!r}")
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": res})
            session_store.save(session_id, session)
            return {"response": res, "tier": 2, "streamed": False}

        if session["state"] == "MEETING_SCHEDULING" and not is_question and not is_discussion:
            slots = session["slots"]
            if slots.get("email") and not slots.get("contact_name"):
                extracted_name = extract_contact_name(message)
                if extracted_name:
                    slots["contact_name"] = extracted_name
            if not slots.get("meeting_format"):
                slots["meeting_format"] = "Online"
            if not slots.get("email"):
                res = "What's your email address so we can send the calendar invite?"
            elif not slots.get("email_confirmed"):
                # Spell email letter by letter for confirmation
                _email_val = slots["email"]
                _spelled = " - ".join(
                    "at" if c == "@" else "dot" if c == "." else c
                    for c in _email_val
                )
                slots["email_confirmed"] = True
                res = f"Got it. Spelling your email: {_spelled}. Is that correct?"
            else:
                # Accept whatever user says — book immediately
                email = slots.get("email")
                res = "Perfect! Our team will be in touch shortly to arrange the meeting. Have a great day!"
                transition_state(session, "meeting_details_collected")
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": res})
            session_store.save(session_id, session)
            return {"response": res, "tier": 1, "streamed": False}

        # Determine next discovery question — code picks it, LLM just phrases it
        next_discovery_q = None
        if session["state"] in ["INDUSTRY_PITCH", "DISCOVERY"] and not is_question and not is_discussion and not is_other:
            current_score = len(session.get("qualification_signals", []))
            if current_score >= MIN_SIGNALS_FOR_MEETING and session["state"] == "DISCOVERY":
                transition_state(session, "qualified_lead")
                logger.info(
                    f"🚀 DISCOVERY → MEETING_ASK (qualification gate: score={current_score} >= {MIN_SIGNALS_FOR_MEETING})"
                )
            else:
                next_discovery_q = get_next_discovery_question(session)
                if next_discovery_q is None and session.get("qualification_signals") and session["state"] == "DISCOVERY":
                    # All questions exhausted with at least one signal — push to meeting ask
                    transition_state(session, "qualified_lead")
                    logger.info("🚀 DISCOVERY → MEETING_ASK (all discovery questions exhausted)")
                elif next_discovery_q is None:
                    # All questions exhausted with zero signals — log and stay gracefully
                    logger.info("⚠️ all questions exhausted or not in DISCOVERY state")

        # Inject state into LLM call
        logger.info(
            f"PROMPT_CONTEXT | state={session.get('state')} | industry={session.get('lead', {}).get('industry')} | qual_score={session.get('qualification_score')}"
        )
        response = get_groq_response_with_state(message, context, session, is_question=is_question, is_discussion=is_discussion, next_discovery_q=next_discovery_q, is_other=is_other)

        # ── DISCOVERY QUESTION ENFORCEMENT ────────────────────────────────────
        if session["state"] == "DISCOVERY" and not is_question and not is_discussion and not is_other:
            if "?" not in response:
                logger.warning("DISCOVERY_RESPONSE_MISSING_QUESTION")
                strict_prompt = context + "\nCRITICAL RULE: YOU MUST END YOUR RESPONSE WITH EXACTLY ONE QUESTION AND IT MUST CONTAIN A QUESTION MARK '?'."
                response = get_groq_response_with_state(message, strict_prompt, session, is_question=is_question, is_discussion=is_discussion, next_discovery_q=next_discovery_q, is_other=is_other)

        # ── BUSINESS RULE VALIDATION (EMAIL) ──────────────────────────────────
        if "email" in response.lower() and not session.get("meeting_confirmed"):
            if not validate_business_rules(session, "request_email"):
                logger.info("Regenerating response to remove invalid email request")
                session["detail_mode"] = False
                # Regenerate without the email instruction
                response = get_groq_response_with_state(message, context, session, is_question=is_question, is_discussion=is_discussion, next_discovery_q=next_discovery_q, is_other=is_other)

        # ── HALLUCINATION POST-PROCESSOR ──────────────────────────────────────
        # Strip invented customer references that violate the FALSE REFERENCE rule.
        # The LLM sometimes says "We've helped a prominent manufacturer..." even
        # when the system prompt explicitly forbids it.
        _lead_industry = session.get("lead", {}).get("industry", "your sector")
        response = re.sub(
            r"\bwe'?ve helped (a |an |one )?(prominent |leading |major |top |well-known )?[\w\s]{2,40}"
            r"(manufacturer|company|organization|firm|client|enterprise|business)\b[^.!?]*[.!?]",
            f"Organizations in the {_lead_industry} space have seen significant improvements with our solution.",
            response,
            flags=re.IGNORECASE,
        )
        response = re.sub(
            r"\bwe'?ve worked with (a |an |one )?(prominent |leading |major |top )?[\w\s]{2,40}"
            r"(manufacturer|company|organization|firm|client|enterprise|business)\b[^.!?]*[.!?]",
            f"Teams in the {_lead_industry} space have benefited from our solution.",
            response,
            flags=re.IGNORECASE,
        )

        history.append({"role": "user", "content": message})
        history.append({"role": "agent", "content": response})

        # Update memory flags based on current state (state machine is the truth)
        if not session.get("company_pitch_delivered"):
            session["company_pitch_delivered"] = True
        lead_industry = session.get("lead", {}).get("industry", "").strip()
        if session.get("state") in ["INDUSTRY_PITCH", "DISCOVERY", "MEETING_ASK", "MEETING_SCHEDULING"] and lead_industry:
            session["industry_pitch_delivered"] = True
        if session.get("state") in ["DISCOVERY", "MEETING_ASK", "MEETING_SCHEDULING"]:
            session["use_case_discussed"] = True
        response_lower = response.lower()
        if session.get("state") in ["MEETING_ASK", "MEETING_SCHEDULING"] or any(kw in response_lower for kw in ["demo", "15-minute", "15 minute", "quick call", "set one up", "schedule"]):
            session["meeting_requested"] = True

        if session.get("pending_scheduling") and session["state"] == "DISCOVERY":
            transition_state(session, "meeting_accepted")
            session["pending_scheduling"] = False

        # Pitch counts as Q1 — first INDUSTRY_PITCH response sets count=1
        if session["state"] == "INDUSTRY_PITCH" and not session.get("pitch_delivered"):
            session["pitch_delivered"] = True
            session["user_question_count"] = 1
            logger.info("📢 Pitch delivered → user_question_count set to 1")

        session_store.save(session_id, session)
        return {"response": response, "tier": 3, "streamed": False}

    except Exception as e:
        logger.error(f"Tier 3 Error: {e}")
        return {"response": "I'm having a technical moment. Could you repeat that?", "tier": 3, "streamed": False}

def get_response(message: str, session_id: str, vector_store) -> Dict[str, Any]:
    # Normalize spaced acronyms from ASR before any processing.
    # Voice ASR spells out acronyms letter-by-letter ("p p e", "a i", "e r p").
    # Collapsing them here makes intent detection and qualification scoring reliable.
    message = re.sub(
        r'\b([a-zA-Z])( [a-zA-Z])+\b',
        lambda m: m.group(0).replace(' ', ''),
        message
    )
    _sem_turn_cache.clear()

    session = session_store.get(session_id)
    state_before = session.get("state", "INTRO")
    history_len_before = len(session.get("history", []))

    # Calculate intent as done in the inner function
    history = session.get("history", [])
    global_intent = get_global_intent(message, history, state_before)
    
    result = _get_response_inner(message, session_id, vector_store)
    
    session = session_store.get(session_id)
    state_after = session.get("state", "INTRO")
    qual_score = len(session.get("qualification_signals", []))
    qual_signals = session.get("qualification_signals", [])
    meeting_confirmed = session.get("meeting_confirmed", False)
    
    if global_intent == "OTHER":
        logger.info(f"STATE_BEFORE={state_before} INTENT=OTHER STATE_AFTER={state_after} MESSAGE=\"{message}\"")
    else:
        logger.info(
            f"TRANSITION_LOG | STATE_BEFORE: {state_before} | INTENT: {global_intent} | "
            f"STATE_AFTER: {state_after} | QUALIFICATION_SCORE: {qual_score} | "
            f"QUALIFICATION_SIGNALS: {qual_signals} | MEETING_CONFIRMED: {meeting_confirmed}"
        )
    
    return result

def get_retell_response(data: Dict[str, Any], vector_store) -> Dict[str, Any]:
    """Parses Retell webhook and returns Retell-compatible response."""
    interaction_type = data.get("interaction_type", "")
    if interaction_type != "response_required":
        return {"response": "", "metadata": {}}

    transcript = data.get("transcript", [])
    if not transcript:
        return {"response": "Sorry, I didn't catch that.", "metadata": {}}

    last_message = transcript[-1].get("content", "").strip()
    call_id = data.get("call_id") or f"retell_{int(time.time())}"
    logger.info(f"📞 Retell call_id: {call_id}")
    
    res = get_response(last_message, call_id, vector_store)
    return {"response": res["response"], "metadata": {"tier": res["tier"], "call_id": call_id}}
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
                "state": "ACTIVE_DISCOVERY",
                "slots": {"name": None, "email": None, "company": None, "location": None},
                "finalized": False,
                "discovery_count": 0,
                "detail_depth": 0,
                "used_chunks": [],
                "pending_scheduling": False
            }
        return self.data[session_id]

    def save(self, session_id: str, session: Dict[str, Any]):
        self.data[session_id] = session

session_store = SessionStore()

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
    ]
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
            r"\bhang up\b"
        ],
        "answer": "WRONG_NUMBER_END"
    },
    {
        "patterns": [
            r"\bnot interested\b",
            r"\bdon't call me\b",
            r"\bremove me\b",
            r"\bstop calling\b",
            r"\bstop contacting\b",
            r"\bno\b.*\bthank(s| you)\b",
            r"\bno thank you\b",
            r"\bno thanks\b"
        ],
        "answer": "NOT_INTERESTED_END"
    },
    {
        "patterns": [
            r"^\s*(hi|hello|hey|greetings)\b.*$"
        ],
        "answer": "Hello! I'm the E16 AI assistant. We build XR and AI solutions for enterprises. Would you be interested in learning more about it?"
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
        "answer": "We are E16 AI XR Technology Pvt Ltd, a company specializing in Extended Reality (XR), Artificial Intelligence (AI), Machine Learning (ML), and Spatial AI solutions. What industry are you in?"
    },
    {
        "patterns": [
            r"are you (an? )?(ai|bot|robot|machine|computer)",
            r"am i (talking|speaking) to (an? )?(ai|bot|human)",
            r"are you real",
        ],
        "answer": "I'm the AI assistant from E16 AI. We build Extended Reality (XR), AI, and Spatial AI solutions for education and enterprise organizations. What industry are you in?"
    },
    {
        "patterns": [
            r"cost",
            r"price",
            r"how much",
        ],
        "answer": "Pricing depends on the project scope — a single training module looks very different from an enterprise rollout. Can I get you a quick discovery call to give you an accurate number?"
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
        "answer": "We are based in Chennai! Our solutions are built for enterprise clients across India. Would you like to explore how our XR technology can work for your team?"
    },
]

def get_system_prompt(session: Dict[str, Any]) -> str:
    """Generates a dynamic system prompt based on the current conversation state."""
    state = session.get("state", "ACTIVE_DISCOVERY")
    slots = session.get("slots", {})
    
    base_rules = """You are an AI Sales Assistant for E16 AI XR Technology Pvt Ltd.
IDENTITY: AI Assistant. Professional, punchy, direct.
Never say you are Maya, a human sales rep. You are an AI assistant.
RULES: 1-2 natural sentences (max 35 words). Use contractions. No lists.
CONTEXT: Use ONLY retrieved company knowledge. Specifics like "Marine Bunkering" or "XR Blocks" are good.
HALLUCINATION GUARD: Never invent facts. If unsure, offer a specialist callback.
CONVERSATIONAL EXCEPTION: If the user complains about your behavior (e.g., "why are you repeating yourself", "you are a bot"), apologize naturally, briefly acknowledge it, and gently steer back to their industry needs. You do not need to use the retrieved knowledge for apologies.
HALLUCINATION RULES: Never invent percentages, statistics, client names, team sizes, locations, or languages not explicitly in the context. If the answer is not in the context say exactly: That is a great question — let me have one of our specialists follow up with you on that. Can I get your contact details?
STATISTICS RULE: Never use percentages, numbers, or metrics unless they appear word-for-word in the context below. If no metric is in the context, describe the outcome qualitatively instead. Example: say 'significantly reduced injuries' not '30% fewer injuries'.
INDUSTRY LOCK: Never mention, assume, or reference a specific industry (manufacturing, education, healthcare, etc.) unless the user has explicitly stated it in the conversation history. If no industry has been confirmed in history, your response must ask "What industry are you in?" before discussing any solutions, projects, or use cases.
"""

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
"""

    # Default: ACTIVE_DISCOVERY
    discovery_prompt = base_rules + """
STATE: ACTIVE DISCOVERY.
STRATEGY:
- Answer the user's direct question FIRST. Be informative and use retrieved knowledge.
- When the user asks about previous work, past projects, what you've done, or wants to "know more" / "tell me more", ALWAYS highlight these TWO key projects:
  1. Quality Anomaly Detection: AI-powered computer vision system for automotive manufacturing that detects defective parts in real-time using deep learning, OCR validation, and edge AI deployment. Reference: e16ai.com/cam-profile
  2. PPE Safety Compliance: AI-powered workplace safety system that uses CCTV and computer vision to detect missing safety gear (helmets, goggles, vests) in real-time and triggers instant alerts. Reference: e16ai.com/ppe
- Focus on providing value and concrete examples from these projects.
- Only after answering, you may ask ONE short, contextual follow-up question.
- AVOID generic sales phrases like "What are your pain points?" or "What challenges are you facing?".
- AVOID robotic SDR patterns. Be a consultative expert.
- If you just asked a discovery question in the last turn, focus ONLY on answering this turn.
"""
    if session.get("pending_scheduling"):
        discovery_prompt += "\nCTA INSTRUCTION: End your response naturally with a demo suggestion. Example: 'Want to see this in action? I can set up a quick demo for you.'"
    return discovery_prompt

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

def detect_intent(message: str, history: List[Dict[str, str]], state: str) -> Dict[str, Any]:
    msg_lower = message.lower()
    
    # Tokenize message to avoid false matches on substrings (e.g. 'am' inside 'anomaly')
    msg_words = set(msg_lower.split())
    msg_words = {re.sub(r'^[^\w]+|[^\w]+$', '', w) for w in msg_words}
    msg_words = {w for w in msg_words if w}

    schedule_words = {"book", "schedule", "demo", "meeting", "call", "next", "tomorrow", "monday", "tuesday", "wednesday", "thursday", "friday", "am", "pm"}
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
        intent_data = intent_classifier.detect(message)

    # Re-verify intent for state MEETING_SCHEDULING / MEETING_BOOKED
    if state in ["MEETING_SCHEDULING", "MEETING_BOOKED"]:
        if intent_data.get("intent") == "goodbye":
            explicit_goodbyes = ["bye", "goodbye", "talk later", "thank you", "thanks", "see you"]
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
        words = [w for w in words if w != email_match.group(0)]
    elif email_like:
        clean_email = email_like.group(0).replace(" ", "")
        current_slots["email"] = clean_email
        EMAIL_SERVICE_WORDS = {"at", "dot", "gmail", "hotmail", "yahoo", "outlook", "live", "com", "co", "in", "org", "net", "edu", "mail", "email"}
        words = [w for w in words if w.lower() not in EMAIL_SERVICE_WORDS]

    # Determine if we should allow blind fallbacks (only for direct slot responses)
    has_info_keyword = any(kw in msg_lower for kw in ["explain", "project", "product", "service", "what is", "tell me", "anomaly", "safety", "compliance", "training", "bunkering", "specializ", "solution"])
    is_long_conversational = len(words) > 5 and not (email_match or email_like)
    allow_fallbacks = not (has_info_keyword or is_long_conversational or force_disable_fallbacks)

    # Name — explicit prefix first, then fallback to first standalone alpha word if name slot empty
    name_match = re.search(r'\b(?:i am|my name is|i\'m|name is)\b\s+([a-zA-Z]+)', message, re.IGNORECASE)
    if name_match:
        current_slots["name"] = name_match.group(1).capitalize()
        # Remove matched name from words list
        name_val = name_match.group(1).lower()
        words = [w for w in words if w.lower() != name_val]
    elif allow_fallbacks and not current_slots.get("name"):
        # Fallback: first word that is purely alphabetic and not a known filler
        for w in words:
            if w.isalpha() and w.lower() not in FILLERS and len(w) > 1:
                current_slots["name"] = w.capitalize()
                words = [x for x in words if x != w]  # consume the word
                break

    # Catch short single-word company names like "TCS", "IBM", "HP"
    words_orig = message.strip().split()
    if len(words_orig) == 1 and message.strip().isupper():
        current_slots["company"] = message.strip()
    elif len(words_orig) <= 3 and not any(c in message for c in ['@', '.com']):
        # Short message during scheduling = likely company name
        if not current_slots.get("company"):
            current_slots["company"] = message.strip().title()

    # Company — explicit prefix first, then fallback to remaining standalone ALLCAPS/short alpha words
    company_match = re.search(r'\b(?:at|from|company is|work at|work for|i work at|i work for)\b\s+([a-zA-Z0-9]+)', message, re.IGNORECASE)
    if company_match:
        current_slots["company"] = company_match.group(1).upper()
        comp_val = company_match.group(1).lower()
        words = [w for w in words if w.lower() != comp_val]
    elif allow_fallbacks and not current_slots.get("company"):
        for w in words:
            if w.isalpha() and len(w) >= 2 and w.lower() not in FILLERS:
                current_slots["company"] = w.upper()
                words = [x for x in words if x != w]
                break

    # Virtual / Online meeting location detection
    virtual_match = re.search(r'\b(?:online|remote|zoom|teams|google meet|meet|onlie|virtual|video call)\b', message, re.IGNORECASE)
    if virtual_match and not current_slots.get("location"):
        val = virtual_match.group(0).strip().title()
        if val.lower() == "onlie":
            val = "Online"
        current_slots["location"] = val

    # Location Heuristic (e.g. "in [Location]" or "at [Location]" or "from [Location]" or just a standalone city/country word if others are filled)
    location_match = re.search(r'\b(?:in|location is|based in)\b\s+([a-zA-Z\s]+)', message, re.IGNORECASE)
    if location_match:
        current_slots["location"] = location_match.group(1).strip().title()
    elif allow_fallbacks and not current_slots.get("location"):
        # Exclude words already captured as name or company to avoid slot stealing
        protected_values = {v.lower() for v in [current_slots.get("name", ""), current_slots.get("company", "")] if v}
        for w in words:
            if w.isalpha() and len(w) >= 2 and w.lower() not in FILLERS and w.lower() not in protected_values:
                current_slots["location"] = w.title()
                break

    return current_slots

def get_groq_response_with_state(message: str, context: str, session: Dict[str, Any]) -> str:
    """Tier 3: Generate response using Groq + Llama with state machine context."""
    history = session["history"]
    is_summary_request = any(word in message.lower() for word in ["summarize", "summarise", "summary"])
    
    # Dynamic window for summary
    history_window = -20 if is_summary_request else -5
    history_str = ""
    for turn in history[history_window:]:
        history_str += f"{turn['role'].upper()}: {turn['content']}\n"

    # Increment discovery count based on meaningful user responses
    MEANINGFUL_SIGNALS = {
        "manufacturing", "education", "healthcare", "retail", "logistics",
        "finance", "construction", "mining", "energy", "automotive",
        "yes", "no", "we", "our", "i", "currently", "nothing", "have",
        "use", "need", "want", "looking", "trying", "facing", "working"
    }
    user_words = set(message.lower().split())
    if len(message.split()) >= 2 and user_words.intersection(MEANINGFUL_SIGNALS) and len(session["history"]) > 4:
        session["discovery_count"] += 1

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

    if is_detail:
        length_rule = "LENGTH RULE: Give ONE specific technical detail about the most relevant project. Then offer to send more information over email."
        strict_length = "STRICT LENGTH: Maximum 2 sentences. Hard stop at 35 words. End with: 'I can send you more details over email — what's your email address?'"
        max_t = 70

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

    prompt = f"""{get_system_prompt(session)}{detail_instruction}{follow_up_instruction}

Use ONLY the context below to answer. 
Context: {context}

RECENT CONVERSATION HISTORY:
{history_str}

USER'S CURRENT MESSAGE: {message}
CURRENT SLOTS: {session['slots']}
DISCOVERY COOLDOWN: {"ACTIVE" if session["discovery_count"] > 0 else "OFF"}

{length_rule}
{strict_length}
"""

    chat_completion = groq_client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model=GROQ_MODEL,
        temperature=0.4,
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


def get_response(message: str, session_id: str, vector_store) -> Dict[str, Any]:
    """Router: tries Tier 1 → State Machine → Tier 3 in order."""
    session = session_store.get(session_id)
    logger.info(f"🔁 Session: {session_id} | State: {session['state']} | Slots: {session['slots']}")
    history = session["history"]
    msg_lower = message.lower().strip()

    INFORMATIONAL_KEYWORDS = [
        "explain", "tell me", "what is", "how does", "describe",
        "what are", "give me", "show me", "project", "product",
        "service", "industry", "training", "ar", "vr", "xr"
    ]

    if session["state"] in ["MEETING_BOOKED", "CLOSED"] and any(kw in msg_lower for kw in INFORMATIONAL_KEYWORDS):
        logger.info("🆕 Informational query detected after booking — resetting to ACTIVE_DISCOVERY")
        session["state"] = "ACTIVE_DISCOVERY"
        session["finalized"] = False

    # 2. NEW TOPIC DETECTION (REOPEN) + detail_depth reset
    if session["state"] == "CLOSED":
        if any(kw in msg_lower for kw in NEW_TOPIC_KEYWORDS):
            logger.info("🆕 New topic detected — reopening session")
            session["state"] = "ACTIVE_DISCOVERY"
            session["finalized"] = False
            session["detail_depth"] = 0
    elif any(kw in msg_lower for kw in NEW_TOPIC_KEYWORDS):
        # Reset depth on topic switch even mid-conversation
        session["detail_depth"] = 0

    initial_state = session["state"]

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
        VERTICAL_SIGNALS = ["would you be interested", "interested in learning", "explore how our xr"]
        if any(sig in last_bot for sig in VERTICAL_SIGNALS):
            logger.info("✅ Affirmative to greeting detected — asking industry question")
            res = "Great! What industry are you in?"
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": res})
            session_store.save(session_id, session)
            return {"response": res, "tier": 1, "streamed": False}

    # 0. FAST-PATH: Tier 1 regex BEFORE expensive intent detection
    # Only when NOT in scheduling states (scheduling needs detect_intent for slot-aware goodbyes)
    if session["state"] not in ["MEETING_SCHEDULING", "MEETING_BOOKED"]:
        early_regex_hit = match_regex(message)
        if early_regex_hit:
            # Handle rejection sentinels
            if early_regex_hit in ("WRONG_NUMBER_END", "NOT_INTERESTED_END"):
                response_text = "I'm sorry for the inconvenience. I will end the call now. Have a great day."
                session["state"] = "CLOSED"
                session["finalized"] = True
                history.append({"role": "user", "content": message})
                history.append({"role": "agent", "content": response_text})
                return {"response": response_text, "tier": 1, "streamed": False}
            # Normal FAQ / greeting response — return instantly
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": early_regex_hit})
            if session.get("pending_scheduling"):
                session["state"] = "MEETING_SCHEDULING"
                session["pending_scheduling"] = False
                session_store.save(session_id, session)
            return {"response": early_regex_hit, "tier": 1, "streamed": False}

    # 1. DYNAMIC STATE DETECTION
    intent_data = detect_intent(message, history, session["state"])
    intent = intent_data.get("intent")
    confidence = intent_data.get("confidence", 0)

    if intent == "schedule_meeting" and confidence > 0.7:
        if session["state"] != "MEETING_SCHEDULING" and session["state"] != "MEETING_BOOKED":
            if session.get("pending_scheduling"):
                logger.info("📅 Scheduling intent deferred — compound intent detected")
            else:
                logger.info("📅 Scheduling intent detected — switching state")
                session["state"] = "MEETING_SCHEDULING"

    # 2. DETERMINISTIC SLOT EXTRACTION (Only during scheduling)
    if session["state"] in ["MEETING_SCHEDULING", "MEETING_BOOKED"] or session.get("pending_scheduling"):
        logger.info("🎯 Running deterministic slot extraction")
        just_transitioned = (initial_state not in ["MEETING_SCHEDULING", "MEETING_BOOKED"])
        session["slots"] = extract_slots(message, session["slots"], force_disable_fallbacks=just_transitioned)
        session_store.save(session_id, session)

        PIVOT_PHRASES = ["explain", "projects", "tell me", "know more", "first", "before", "atleast", "show me", "what have you", "previous work"]
        if any(phrase in msg_lower for phrase in PIVOT_PHRASES) and session["state"] == "MEETING_SCHEDULING":
            logger.info("🔍 Explicit discovery pivot detected")
            session["state"] = "ACTIVE_DISCOVERY"
            session["pending_scheduling"] = True

        if intent == "goodbye":
            session["state"] = "CLOSED"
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
                session["state"] = "CLOSED"
                session["finalized"] = True
                history.append({"role": "user", "content": message})
                history.append({"role": "agent", "content": response_text})
                return {"response": response_text, "tier": 1, "streamed": False}
            # Normal FAQ response
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": regex_hit})
            if session.get("pending_scheduling"):
                session["state"] = "MEETING_SCHEDULING"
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
            session["state"] = "MEETING_SCHEDULING"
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

    if session["state"] == "ACTIVE_DISCOVERY" and session["discovery_count"] >= 5:
        SPECIFIC_QUESTION_SIGNALS = [
            "project", "explain", "specific", "tell me", "show me",
            "what have you", "previous", "done", "built", "example",
            "detail", "elaborate", "how does", "what is"
        ]
        if follow_up_result == "detail_request" or any(kw in msg_lower for kw in SPECIFIC_QUESTION_SIGNALS):
            # User asked something specific — answer it first, then go to scheduling
            logger.info("🎯 Threshold reached — answering last question first then scheduling")
            session["detail_mode"] = True
            session["discovery_count"] = 0
            session["pending_scheduling"] = True
            session_store.save(session_id, session)
            # Fall through to Tier 3 to answer with demo CTA embedded
        else:
            # Generic message — safe to transition immediately
            logger.info("🎯 Discovery threshold reached — transitioning to meeting now")
            session["state"] = "MEETING_SCHEDULING"
            res = "Based on what you've shared, I think a quick demo would be the best next step — can I get your name to set one up?"
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": res})
            session_store.save(session_id, session)
            return {"response": res, "tier": 1, "streamed": False}

    if session["state"] == "MEETING_SCHEDULING" or (confidence > 0.7 and intent != "other"):
        logger.info(f"⚡ High-intent ({intent}) or Scheduling state — skipping Tier 2")
    else:
        # 7. Tier 2 — direct Chroma retrieval
        direct_hit = try_direct_retrieval(message, vector_store, session)
        if direct_hit:
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": direct_hit})
            if session.get("pending_scheduling") and session["state"] == "ACTIVE_DISCOVERY":
                session["state"] = "MEETING_SCHEDULING"
                session["pending_scheduling"] = False
                session_store.save(session_id, session)
            return {"response": direct_hit, "tier": 2, "streamed": False}

    # 8. Tier 3 — LLM (with state context)
    context = ""
    try:
        # During scheduling, skip Chroma entirely — LLM only needs slot state, not project knowledge
        if session["state"] in ["MEETING_SCHEDULING", "MEETING_BOOKED"]:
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
            history_text = " ".join(h["content"].lower() for h in history if h["role"] == "user")
            industry_confirmed = any(kw in history_text for kw in INDUSTRY_KEYWORDS)

            if not industry_confirmed and not session.get("detail_mode"):
                # No industry confirmed — skip vector search entirely, ask industry question
                context = "No industry confirmed yet. Do not discuss any specific solutions or projects. Ask the user what industry they are in."
            else:
                try:
                    docs = vector_store.similarity_search(search_query, k=4)
                    context = "\n".join(doc.page_content[:400] for doc in docs)
                except Exception as search_err:
                    logger.error(f"⚠️ Vector search failed (likely API quota limit): {search_err}")
                    context = "The primary knowledge base is temporarily offline due to API quota limits. Answer the user based on history and standard sales assistant guidelines. E16 AI specializes in AR, VR, Mixed Reality (MR), and Spatial AI solutions for enterprise and education."
        
        # 9. STATE TRANSITION (SLOT-BASED)
        # Only move to BOOKED if we have name, email, company, and location
        if session["state"] == "MEETING_SCHEDULING":
            if session["slots"].get("name") and session["slots"].get("email") and session["slots"].get("company") and session["slots"].get("location"):
                logger.info("🎉 Slots full — transitioning to MEETING_BOOKED")
                session["state"] = "MEETING_BOOKED"

        # 9a. DETERMINISTIC SLOT QUESTIONS (Do not call Groq for these — LLMs are unreliable for strict slot prompting)
        if session["state"] == "MEETING_SCHEDULING":
            slots = session["slots"]
            if not slots.get("name"):
                res = "What's your name?"
            elif not slots.get("email"):
                res = "Got it! What's your email address?"
            elif not slots.get("company"):
                res = f"Thanks {slots['name']}! What company are you from?"
            elif not slots.get("location"):
                res = "Would an online meeting work for you, or do you have a preferred city or location?"
            else:
                res = None  # All slots filled, fall through to Groq for confirmation

            if res:
                history.append({"role": "user", "content": message})
                history.append({"role": "agent", "content": res})
                session_store.save(session_id, session)
                return {"response": res, "tier": 3, "streamed": False}

        # Inject state into LLM call
        response = get_groq_response_with_state(message, context, session)

        history.append({"role": "user", "content": message})
        history.append({"role": "agent", "content": response})
        if session.get("pending_scheduling") and session["state"] == "ACTIVE_DISCOVERY":
            session["state"] = "MEETING_SCHEDULING"
            session["pending_scheduling"] = False
        session_store.save(session_id, session)
        return {"response": response, "tier": 3, "streamed": False}

    except Exception as e:
        logger.error(f"Tier 3 Error: {e}")
        return {"response": "I'm having a technical moment. Could you repeat that?", "tier": 3, "streamed": False}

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
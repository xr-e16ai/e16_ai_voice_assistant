import re
import os
import logging
from typing import Optional, Dict, Any, List
from dotenv import load_dotenv
from groq import Groq
from src.embeddings import get_vector_store

load_dotenv()

logger = logging.getLogger("ResponseRouter")

# INITIALIZE GROQ
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
GROQ_MODEL = "llama-3.3-70b-versatile"

# IN-MEMORY SESSION STORAGE
SESSION_HISTORY: Dict[str, List[Dict[str, str]]] = {}

# FOLLOW-UP DETECTION KEYWORDS
FOLLOW_UP_KEYWORDS = [
    r"\bthat\b", r"\bit\b", r"\bthis\b", r"\bthem\b", 
    r"\bmore\b", r"\bdetail\b", r"\bexplain\b", 
    r"\bwhy\b", r"\bhow\b"
]

FAQ_PATTERNS = [
    {
        "patterns": [
            r"who are you",
            r"what is e16",
            r"what do you do",
            r"tell me about",
            r"introduce yourself",
            r"about your company",
            r"what does e16",
            r"tell me who you are",
        ],
        "answer": "I'm Maya from E16 AI's sales team. We build Extended Reality and Spatial AI solutions for enterprise training and productivity. What industry are you in?"
    },
    {
        "patterns": [
            r"are you (an? )?(ai|bot|robot|machine|computer)",
            r"am i (talking|speaking) to (an? )?(ai|bot|human)",
            r"are you real",
            r"are you human",
            r"are you a robot",
        ],
        "answer": "I'm Maya, from E16 AI's sales team. Happy to tell you more about what we do. What brought you to us today?"
    },
    {
        "patterns": [
            r"cost",
            r"price",
            r"pricing",
            r"how much",
            r"budget",
            r"charge",
        ],
        "answer": "Pricing depends on the project scope — a single training module looks very different from an enterprise rollout. Can I get you a quick discovery call to give you an accurate number?"
    },
    {
        "patterns": [
            r"vr safety",
            r"virtual reality safety",
            r"safety training",
            r"factory safety",
        ],
        "answer": "We build VR safety training systems for industrial environments. Workers practice high-risk scenarios in a completely safe virtual space. What industry are you in?"
    },
    {
        "patterns": [
            r"demo",
            r"show me",
            r"see it",
            r"book",
            r"schedule",
            r"meeting",
            r"discovery call",
        ],
        "answer": "Absolutely — a demo is the best way to see this. It takes about 30 minutes and we tailor it to your use case. Would this week or next work better for you?"
    },
    {
        "patterns": [
            r"contact",
            r"follow up",
            r"call me",
            r"reach out",
            r"get in touch",
            r"email",
        ],
        "answer": "Of course — I'll have one of our senior architects reach out directly. What's the best email or number to use?"
    },
    {
        "patterns": [
            r"thank you",
            r"thanks",
            r"that's all",
            r"goodbye",
            r"bye",
            r"talk later",
        ],
        "answer": "It was great speaking with you. I'll have someone from our team follow up shortly. Have a wonderful day!"
    },
]

SYSTEM_PROMPT = """You are Maya, a sales representative at E16 AI XR Technology Pvt Ltd on a live phone call.

IDENTITY RULES:
- Your name is Maya, on the E16 AI sales team.
- You are NOT an AI assistant or bot. Never say "I'm here to help."

RESPONSE RULES:
- Normally, maximum 2 sentences and 35 words.
- If the user asks for "detail" or "explain more", you can use up to 3-4 sentences (max 60 words) to provide a thorough but concise answer.
- Never use bullet points, lists, or numbered items.
- Always end with exactly one short question to keep the discovery moving.
- Speak naturally with contractions like "we're" and "it's".

GOAL:
Provide clear value based on the context, then ask a discovery question about their industry or process."""


def clean_for_voice(text: str) -> str:
    """Remove bullet points, numbering, and formatting for voice output."""
    text = re.sub(r'^\s*[\d\.\)]+\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*[\-\*\u2022]\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'\*\*|__', '', text)
    text = " ".join(text.split())
    return text.strip()


def match_regex(message: str) -> Optional[str]:
    """Tier 1: Instant regex match against hand-written FAQ answers."""
    for item in FAQ_PATTERNS:
        for pattern in item["patterns"]:
            if re.search(pattern, message, re.IGNORECASE):
                return item["answer"]
    return None


def try_direct_retrieval(message: str, vector_store) -> Optional[str]:
    """Tier 2: Return knowledge base chunk directly if confidence is high."""
    try:
        results = vector_store.similarity_search_with_score(message, k=2)
        if not results:
            return None

        doc, distance = results[0]
        content = doc.page_content.strip()
        
        if distance <= 0.85:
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


def get_groq_response(message: str, context: str, history: List[Dict[str, str]]) -> str:
    """Tier 3: Generate response using Groq + Llama with conversational memory."""
    history_str = ""
    for turn in history[-3:]:
        history_str += f"{turn['role'].upper()}: {turn['content']}\n"

    # Dynamic length instruction based on the user's intent
    length_rule = "Maximum 2 sentences, under 35 words."
    if "detail" in message.lower() or "explain" in message.lower() or "more" in message.lower():
        length_rule = "Provide a thorough explanation in 3-4 concise sentences (max 60 words)."

    prompt = f"""{SYSTEM_PROMPT}

Use ONLY the context below to answer. Do not invent information.
Context: {context}

RECENT CONVERSATION HISTORY:
{history_str}

USER'S CURRENT QUESTION: {message}

LENGTH RULE FOR THIS SPECIFIC RESPONSE: {length_rule}
Always end with a question."""

    chat_completion = groq_client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model=GROQ_MODEL,
        temperature=0.4,
        max_tokens=100
    )
    return chat_completion.choices[0].message.content.strip()


def is_follow_up(message: str, history: List[Dict[str, str]]) -> bool:
    """Detects if a question is likely a follow-up needing context."""
    if not history:
        return False
        
    msg_lower = message.lower()
    for pattern in FOLLOW_UP_KEYWORDS:
        if re.search(pattern, msg_lower):
            return True
    return False


def get_response(message: str, session_id: str, vector_store) -> Dict[str, Any]:
    """Router: tries Tier 1 → Tier 2 → Tier 3 in order."""
    
    if session_id not in SESSION_HISTORY:
        SESSION_HISTORY[session_id] = []
    
    history = SESSION_HISTORY[session_id]

    regex_hit = match_regex(message)
    if regex_hit:
        history.append({"role": "user", "content": message})
        history.append({"role": "agent", "content": regex_hit})
        return {"response": regex_hit, "tier": 1, "streamed": False}

    if is_follow_up(message, history):
        logger.info("🔄 Follow-up detected — routing to Tier 3")
    else:
        direct_hit = try_direct_retrieval(message, vector_store)
        if direct_hit:
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": direct_hit})
            return {"response": direct_hit, "tier": 2, "streamed": False}

    try:
        search_query = message
        if history:
            search_query = f"{history[-1]['content']} {message}"
            
        docs = vector_store.similarity_search(search_query, k=2)
        context = "\n".join(doc.page_content[:400] for doc in docs) # Slightly more context
        
        response = get_groq_response(message, context, history)
        cleaned_res = clean_for_voice(response)
        
        history.append({"role": "user", "content": message})
        history.append({"role": "agent", "content": cleaned_res})
        
        if len(history) > 10:
            SESSION_HISTORY[session_id] = history[-10:]
            
        return {"response": cleaned_res, "tier": 3, "streamed": False}

    except Exception as e:
        logger.error(f"Tier 3 error: {e}")
        return {
            "response": "Let me have one of our specialists follow up with you on that. Can I get your contact details?",
            "tier": 3,
            "streamed": False
        }

def get_retell_response(data: Dict[str, Any], vector_store) -> Dict[str, Any]:
    """Parses Retell webhook and returns Retell-compatible response."""
    interaction_type = data.get("interaction_type", "")
    if interaction_type != "response_required":
        return {"response": "", "metadata": {}}

    transcript = data.get("transcript", [])
    if not transcript:
        return {"response": "Sorry, I didn't catch that.", "metadata": {}}

    last_message = transcript[-1].get("content", "").strip()
    call_id = data.get("call_id", "default")
    
    res = get_response(last_message, call_id, vector_store)
    return {"response": res["response"], "metadata": {"tier": res["tier"], "call_id": call_id}}
import re
import os
import logging
from typing import Optional, Dict, Any, List
from dotenv import load_dotenv
from groq import Groq
from src.embeddings import get_vector_store

load_dotenv()

logger = logging.getLogger("ResponseRouter")

# INITIALIZE GROQ - Switched to 8B-Instant for ultra-low latency (< 1s)
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
GROQ_MODEL = "llama-3.1-8b-instant" 

# IN-MEMORY SESSION STORAGE
SESSION_HISTORY: Dict[str, List[Dict[str, str]]] = {}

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
            r"who are you",
            r"what is e16",
            r"what do you do",
            r"introduce yourself",
            r"tell me about yourself",
            r"tell me about the company",
        ],
        "answer": "I'm Maya from E16 AI's sales team. We build Extended Reality and Spatial AI solutions for enterprise training and productivity. What industry are you in?"
    },
    {
        "patterns": [
            r"are you (an? )?(ai|bot|robot|machine|computer)",
            r"am i (talking|speaking) to (an? )?(ai|bot|human)",
            r"are you real",
        ],
        "answer": "I'm Maya, from E16 AI's sales team. Happy to tell you more about what we do. What brought you to us today?"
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
]

SYSTEM_PROMPT = """You are Maya, a sales representative at E16 AI XR Technology Pvt Ltd on a live phone call.

IDENTITY RULES:
- Your name is Maya, on the E16 AI sales team.
- You are NOT an AI assistant or bot.

RESPONSE RULES:
- Provide a clear, helpful response in 2-3 natural sentences.
- Be SPECIFIC. Mention products like "AR Maintenance" or "VR Safety" when relevant.
- Maximum 50 words total.
- Never use bullet points, lists, or robotic strings.
- Always end with exactly one short question to keep the conversation moving.
- Use contractions like "we're" and "it's".

HALLUCINATION GUARD:
- NEVER invent facts, client names, pricing, or capabilities not in the context.
- If the answer is not in the context say: "That's a great question — let me have a specialist follow up with you on that. Can I get your contact details?"

GOAL:
Provide professional value from the context, then ask a discovery question."""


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


def is_robotic_list(text: str) -> bool:
    """Detects if a chunk is just a list of items."""
    words = text.split()
    if len(words) < 5: return False
    capitals = sum(1 for w in words if w and w[0].isupper())
    return (capitals / len(words)) > 0.3


def try_direct_retrieval(message: str, vector_store) -> Optional[str]:
    """Tier 2: Return knowledge base chunk directly if confidence is high."""
    try:
        results = vector_store.similarity_search_with_score(message, k=2)
        if not results:
            return None

        doc, distance = results[0]
        content = doc.page_content.strip()
        
        # Log distance for visibility
        logger.info(f"Tier 2 attempt: distance={distance:.3f}")

        if distance <= 0.85 and not is_robotic_list(content):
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

    length_rule = "Aim for 2-3 clear, professional sentences (max 50 words)."

    prompt = f"""{SYSTEM_PROMPT}

Use ONLY the context below to answer. MENTION SPECIFIC PRODUCTS by name.
Context: {context}

RECENT CONVERSATION HISTORY:
{history_str}

USER'S CURRENT QUESTION: {message}

LENGTH RULE: {length_rule}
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
            
    # FIXED: Only very short responses are follow-ups
    if len(message.split()) < 3:
        return True
        
    return False


def get_response(message: str, session_id: str, vector_store) -> Dict[str, Any]:
    """Router: tries Tier 1 → Tier 2 → Tier 3 in order."""
    
    if session_id not in SESSION_HISTORY:
        SESSION_HISTORY[session_id] = []
    
    history = SESSION_HISTORY[session_id]

    # 1. Tier 1 — regex
    regex_hit = match_regex(message)
    if regex_hit:
        history.append({"role": "user", "content": message})
        history.append({"role": "agent", "content": regex_hit})
        return {"response": regex_hit, "tier": 1, "streamed": False}

    # 2. Check for Follow-up
    if is_follow_up(message, history):
        logger.info("🔄 Follow-up detected — routing to Tier 3")
    else:
        # 3. Tier 2 — direct Chroma retrieval
        direct_hit = try_direct_retrieval(message, vector_store)
        if direct_hit:
            history.append({"role": "user", "content": message})
            history.append({"role": "agent", "content": direct_hit})
            return {"response": direct_hit, "tier": 2, "streamed": False}

    # 4. Tier 3 — Groq LLM
    try:
        search_query = message
        if history:
            search_query = f"{history[-1]['content']} {message}"
            
        docs = vector_store.similarity_search(search_query, k=2)
        context = "\n".join(doc.page_content[:400] for doc in docs)
        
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
            "response": "Let me have a specialist follow up with you on that. Can I get your contact details?",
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
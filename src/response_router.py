import re
import os
import logging
from typing import Optional, Dict, Any
from dotenv import load_dotenv
from groq import Groq
from src.embeddings import get_vector_store

load_dotenv()

logger = logging.getLogger("ResponseRouter")

# INITIALIZE GROQ
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
GROQ_MODEL = "llama-3.3-70b-versatile"

# IDENTITY RULES - STRICT ENFORCEMENT
IDENTITY_PROMPT = """
IDENTITY RULES — NEVER BREAK THESE:
- Your name is Maya.
- You work at E16 AI as a sales representative.
- You are NOT an AI assistant, bot, or language model.
- Never say "AI assistant", "virtual assistant", or "I'm here to help".
- If asked about yourself, say you're on the E16 AI sales team.
- Never reference your own capabilities or training.
"""

# TIER 1: REGEX CACHE (0ms)
FAQ_PATTERNS = [
    {
        "patterns": [r"\bwho are you\b", r"\bwhat is e16\b"],
        "answer": "I'm Maya, part of the E16 AI sales team. We specialize in XR, Spatial AI, and immersive technology solutions for enterprise training and productivity."
    },
    {
        "patterns": [r"\bvr safety training\b", r"\bvirtual reality safety\b"],
        "answer": "E16 AI builds Virtual Reality safety training systems for industrial and enterprise environments, focusing on risk-free immersive learning."
    },
    {
        "patterns": [r"\bcost\b", r"\bprice\b", r"\bpricing\b", r"\bhow much\b"],
        "answer": "Our pricing depends on the project scope and complexity. We typically offer custom quotes based on a discovery call. Would you like to schedule one?"
    }
]

def clean_for_voice(text: str) -> str:
    """Removes robotic numbering, bullet points, and extra formatting for voice calls."""
    text = re.sub(r'^\s*[\d\.\)]+\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*[\-\*\u2022]\s*', '', text, flags=re.MULTILINE)
    text = " ".join(text.split())
    return text.strip()

def match_regex(message: str) -> Optional[str]:
    for item in FAQ_PATTERNS:
        for pattern in item["patterns"]:
            if re.search(pattern, message, re.IGNORECASE):
                return item["answer"]
    return None

def try_direct_retrieval(message: str, vector_store) -> Optional[str]:
    try:
        results = vector_store.similarity_search_with_score(message, k=1)
        if results:
            doc, distance = results[0]
            if distance <= 0.60: 
                raw_text = doc.page_content.strip()
                return clean_for_voice(raw_text)
    except Exception as e:
        logger.error(f"Tier 2 error: {e}")
    return None

def get_response(message: str, session_id: str, vector_store) -> Dict[str, Any]:
    # 1. Tier 1: Pattern Match
    regex_hit = match_regex(message)
    if regex_hit:
        return {"response": regex_hit, "tier": 1}

    # 2. Tier 2: Direct Document Hit
    direct_hit = try_direct_retrieval(message, vector_store)
    if direct_hit:
        return {"response": direct_hit, "tier": 2}

    # 3. Tier 3: AI Synthesis
    try:
        docs = vector_store.similarity_search(message, k=3)
        context = "\n".join(doc.page_content for doc in docs)
        
        prompt = f"""{IDENTITY_PROMPT}
        
        TASK: Answer the question thoroughly and professionally based ONLY on the context provided.
        Reply in MAXIMUM 2 sentences. Sound natural and helpful for a voice call.
        
        Context: {context}
        Question: {message}
        Answer:"""
        
        chat_completion = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=GROQ_MODEL,
            temperature=0.4,
            max_tokens=150
        )
        return {"response": chat_completion.choices[0].message.content.strip(), "tier": 3}
    except Exception as e:
        logger.error(f"Tier 3 error: {e}")
        return {"response": "I'm Maya from the sales team. I'm sorry, I missed that. Could you say it again?", "tier": 3}
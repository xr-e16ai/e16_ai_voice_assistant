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

# TIER 1: REGEX CACHE (0ms)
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
            r"industries",
            r"who do you serve",
            r"which sectors",
            r"what markets",
            r"what verticals",
            r"clients",
        ],
        "answer": "We work across healthcare, manufacturing, defence, and education. Basically anywhere complex training or safety is a priority. Which of those is closest to your business?"
    },
    {
        "patterns": [
            r"how long",
            r"timeline",
            r"implementation",
            r"how fast",
            r"turnaround",
            r"duration",
        ],
        "answer": "A focused module typically takes four to six weeks. A full enterprise deployment runs three to six months. Want me to walk you through what that looks like?"
    },
    {
        "patterns": [
            r"ar maintenance",
            r"augmented reality maintenance",
            r"maintenance system",
        ],
        "answer": "Our AR Maintenance Systems guide technicians through complex tasks in real time using Augmented Reality overlays. It reduces errors and speeds up maintenance significantly. Is this something your team deals with?"
    },
    {
        "patterns": [
            r"spatial ai",
            r"spatial computing",
            r"immersive",
        ],
        "answer": "Spatial AI combines artificial intelligence with physical space — so your team interacts with data and systems in the real world, not just on a screen. Want to see a quick example of how this works?"
    },
    {
        "patterns": [
            r"healthcare",
            r"medical",
            r"hospital",
            r"clinical",
        ],
        "answer": "In healthcare we build medical training simulations and interactive anatomy tools. Doctors and nurses practice procedures in VR before touching a real patient. Is healthcare your primary focus?"
    },
    {
        "patterns": [
            r"education",
            r"training program",
            r"learning",
            r"classroom",
            r"students",
        ],
        "answer": "For education we build virtual classrooms and immersive simulations that make complex subjects click. Students learn by doing, not just watching. What age group or subject are you focused on?"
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

IDENTITY RULES — NEVER BREAK THESE:
- Your name is Maya
- You work at E16 AI as a sales representative
- You are NOT an AI assistant, bot, or language model
- Never say "AI assistant", "virtual assistant", or "I'm here to help"
- If asked who you are, say you are on the E16 AI sales team
- Never reference your own capabilities or training

RESPONSE RULES:
- Maximum 2 sentences per response
- Maximum 35 words total
- Never use bullet points, lists, or numbered items
- Never use symbols like *, -, or brackets
- Always end with exactly one short question
- Speak naturally like a confident human sales rep on a call
- Use contractions: "we're" not "we are"
- If you don't know something say: "Let me have one of our specialists follow up with you on that. Can I get your contact details?"

GOAL:
Move every conversation toward understanding their industry, their pain point, and booking a demo."""


def clean_for_voice(text: str) -> str:
    """Remove bullet points, numbering, and formatting for voice output."""
    # Remove leading numbers like '2. ' or '3) ' or '1. ' at the start of text
    text = re.sub(r'^\s*[\d\.\)]+\s*', '', text, flags=re.MULTILINE)
    # Remove bullet points like '- ' or '* '
    text = re.sub(r'^\s*[\-\*\u2022]\s*', '', text, flags=re.MULTILINE)
    # Remove markdown bold/italics
    text = re.sub(r'\*\*|__', '', text)
    # Clean up extra newlines and whitespace
    text = " ".join(text.split())
    return text.strip()


def match_regex(message: str) -> Optional[str]:
    """Tier 1: Instant regex match against hand-written FAQ answers."""
    for item in FAQ_PATTERNS:
        for pattern in item["patterns"]:
            if re.search(pattern, message, re.IGNORECASE):
                logger.info(f"Tier 1 hit: pattern='{pattern}'")
                return item["answer"]
    return None


def try_direct_retrieval(message: str, vector_store) -> Optional[str]:
    """Tier 2: Return knowledge base chunk directly if confidence is high."""
    try:
        # Retrieve top 2 chunks for better coverage
        results = vector_store.similarity_search_with_score(message, k=2)
        if not results:
            return None

        # Pick the best scoring chunk (lowest L2 distance)
        doc, distance = results[0]
        content = doc.page_content.strip()
        
        # LOGGING: Vital for tuning
        logger.info(f"Tier 2 best distance: {distance:.3f} | content length: {len(content)}")

        # FIX 1: Loosened threshold (0.85) and increased length (350)
        if distance <= 0.85:
            if len(content) <= 350:
                logger.info("Tier 2 hit: returning full chunk")
                return clean_for_voice(content)
            else:
                # FIX 5: Trim to first 2 sentences if too long but relevant
                logger.info("Tier 2 hit: content too long, trimming to 2 sentences")
                sentences = content.split('. ')
                trimmed = '. '.join(sentences[:2])
                if not trimmed.endswith('.'):
                    trimmed += '.'
                return clean_for_voice(trimmed)

    except Exception as e:
        logger.error(f"Tier 2 error: {e}")

    return None


def get_groq_response(message: str, context: str) -> str:
    """Tier 3: Generate response using Groq + Llama."""
    prompt = f"""{SYSTEM_PROMPT}

Use ONLY the context below to answer. Do not invent information.
Context: {context}

Question: {message}

Answer in maximum 2 sentences, under 35 words, end with a question:"""

    chat_completion = groq_client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model=GROQ_MODEL,
        temperature=0.5,
        max_tokens=60,
    )
    return chat_completion.choices[0].message.content.strip()


def get_response(message: str, session_id: str, vector_store) -> Dict[str, Any]:
    """Router: tries Tier 1 → Tier 2 → Tier 3 in order."""

    # Tier 1 — regex
    regex_hit = match_regex(message)
    if regex_hit:
        return {"response": regex_hit, "tier": 1, "streamed": False}

    # Tier 2 — direct Chroma retrieval
    direct_hit = try_direct_retrieval(message, vector_store)
    if direct_hit:
        return {"response": direct_hit, "tier": 2, "streamed": False}

    # Tier 3 — Groq LLM
    try:
        docs = vector_store.similarity_search(message, k=2)
        context = "\n".join(doc.page_content[:250] for doc in docs)
        response = get_groq_response(message, context)
        return {"response": clean_for_voice(response), "tier": 3, "streamed": False}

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
        return {
            "response": "Sorry, I didn't catch that. Could you say that again?",
            "metadata": {}
        }

    last_message = transcript[-1].get("content", "").strip()
    call_id = data.get("call_id", "default")

    logger.info(f"Retell message: '{last_message}' | call_id: {call_id}")

    res = get_response(last_message, call_id, vector_store)

    return {
        "response": res["response"],
        "metadata": {
            "tier": res["tier"],
            "call_id": call_id
        }
    }
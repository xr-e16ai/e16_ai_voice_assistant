import re

FAQ_PATTERNS = [
    {
        "patterns": [
            r"\bwrong number\b",
            r"\bwrong person\b",
            r"\bnot me\b",
            r"\byou have the wrong number\b",
            r"\bplease hang up\b",
            r"\bplease end call\b"
        ],
        "answer": "WRONG_NUMBER_END"
    }
]

def match_regex(message: str):
    cleaned = message.strip()
    no_punct = re.sub(r'[^\w\s]', '', cleaned).strip()
    
    for item in FAQ_PATTERNS:
        for pattern in item["patterns"]:
            if re.search(pattern, cleaned, re.IGNORECASE) or re.search(pattern, no_punct, re.IGNORECASE):
                return item["answer"]
    return None

import json

payloads = [
    "Wrong number.",
    "Wrong number",
    "wrong number",
    "Wrong number!",
    "Wrong number...",
    "wrong number ",
    " Wrong number ",
    "Hello? What? Wrong number."
]

for p in payloads:
    print(f"Testing '{p}': {match_regex(p)}")


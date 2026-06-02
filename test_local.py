import os
from dotenv import load_dotenv

load_dotenv()

from src.response_router import get_response, session_store
from src.embeddings import get_vector_store

print("Loading Vector Store...")
vector_store = get_vector_store()
print("✅ Ready for Local Test!\n" + "="*50)

session_id = "local_test_123"

test_messages = [
    "hello.",
    "Okay. You let me know what you in what you specialize",
    "It won't be necessary. Bye."
]

for msg in test_messages:
    print(f"\n👤 USER : {msg}")
    res = get_response(msg, session_id, vector_store)
    print(f"🤖 AGENT: {res['response']}")
    print(f"   [Tier: {res['tier']}]")

print("\n" + "="*50)
print("✅ Local test complete.")

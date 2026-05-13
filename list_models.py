import os
from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

from google import genai

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

print("=== Available chat/generate models ===")
for m in client.models.list():
    name = m.name or ""
    if "gemini" in name.lower():
        print(name)

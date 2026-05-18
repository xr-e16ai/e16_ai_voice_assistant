import asyncio
from src.response_router import get_response

response = get_response("hello", "test_debug")
print(response)

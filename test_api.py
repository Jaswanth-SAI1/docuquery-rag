import os
from dotenv import load_dotenv
from google import genai
from google.genai import errors

load_dotenv()
print("Key loaded:", bool(os.getenv("GEMINI_API_KEY")))

client = genai.Client()

try:
    models = [m.name for m in client.models.list()]
    print("Available models (first 10):", models[:10])
except errors.APIError as e:
    print("LIST MODELS ERROR:", e.code, e.status, e.message)

try:
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents="Say hello in 3 words.",
    )
    print("SUCCESS:", response.text)
except errors.APIError as e:
    print("GENERATE ERROR:", e.code, e.status, e.message)
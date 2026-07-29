import os
import requests

# Clean string formatting automatically
raw_key = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_API_KEY = raw_key.strip().strip('"').strip("'")

# Target explicit FREE model endpoint
MODEL_ID = "google/gemini-3.6-flash:free"

headers = {
    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
    "Content-Type": "application/json",
}

payload = {
    "model": MODEL_ID,
    "messages": [{"role": "user", "content": "Hello! Reply with 'OK'"}],
}

res = requests.post(
    "https://openrouter.ai/api/v1/chat/completions",
    headers=headers,
    json=payload,
)

print(f"Status Code: {res.status_code}")
print(f"Response: {res.text}")
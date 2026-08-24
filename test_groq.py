import os
from dotenv import load_dotenv
from groq import Groq

# Load variables from .env
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY was not found in .env")

# Create Groq client
client = Groq(api_key=api_key)

# Send test request
response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {
            "role": "user",
            "content": "Say hello and confirm that the Groq API is working."
        }
    ],
    temperature=0
)

# Print response
print("Groq response:")
print(response.choices[0].message.content)
from dotenv import load_dotenv
from groq import Groq

# Load variables from .env
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY was not found in .env")

# Create Groq client
client = Groq(api_key=api_key)

# Send test request
response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {
            "role": "user",
            "content": "Say hello and confirm that the Groq API is working."
        }
    ],
    temperature=0
)

# Print response
print("Groq response:")
print(response.choices[0].message.content)
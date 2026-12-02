import os

from dotenv import load_dotenv
from google import genai

from config import GEMINI_LLM_MODEL

load_dotenv()


def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing from .env")

    return genai.Client(api_key=api_key)


def generate_response(prompt: str) -> str:
    """Generate a text response using Gemini."""

    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    client = get_gemini_client()

    response = client.models.generate_content(
        model=GEMINI_LLM_MODEL,
        contents=prompt,
    )

    answer = response.text

    if not answer or not answer.strip():
        raise RuntimeError("Gemini returned an empty response.")

    return answer.strip()

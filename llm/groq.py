import os

from dotenv import load_dotenv
from groq import Groq

from config import GROQ_LLM_MODEL

load_dotenv()

MAX_COMPLETION_TOKENS = [4096, 8192]


def get_groq_client():
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing from .env")

    return Groq(api_key=api_key)


def extract_response_content(response) -> str:
    """Extract and validate text from Groq response."""

    if not response.choices:
        raise RuntimeError("Groq returned no response choices.")

    choice = response.choices[0]
    finish_reason = choice.finish_reason

    # Check truncation BEFORE returning content.
    if finish_reason == "length":
        raise RuntimeError(
            "Groq response was truncated because it reached "
            "the completion token limit. "
            f"Model: {response.model}. "
            f"Response ID: {response.id}"
        )

    message = choice.message
    answer = message.content

    if isinstance(answer, str) and answer.strip():
        return answer.strip()

    raise RuntimeError(
        "Groq returned an empty response. "
        f"Finish reason: {finish_reason}. "
        f"Model: {response.model}. "
        f"Response ID: {response.id}"
    )


def generate_response(prompt: str) -> str:
    """Generate a text response using Groq with token-limit retry."""

    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    client = get_groq_client()

    last_error = None

    for token_limit in MAX_COMPLETION_TOKENS:
        try:
            response = client.chat.completions.create(
                model=GROQ_LLM_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                temperature=0.2,
                max_completion_tokens=token_limit,
                reasoning_effort="low",
                include_reasoning=False,
            )

            return extract_response_content(response)

        except RuntimeError as error:
            last_error = error

            # Retry with a larger token limit only
            # when the response was truncated.
            if "truncated" in str(error).lower():
                continue

            raise

        except Exception as error:
            raise RuntimeError(f"Groq API request failed: {error}") from error

    raise RuntimeError(
        "Groq failed after increasing the token limit. " f"Last error: {last_error}"
    )

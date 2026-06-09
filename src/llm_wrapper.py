

# =====================================
# LLM Wrapper
# =====================================

import os

from dotenv import load_dotenv
from groq import Groq
from openai import OpenAI

# Load environment variables
load_dotenv()


# =====================================
# Configuration
# =====================================

LLM_PROVIDER = "groq"

# =====================================
# Create Groq Client
# =====================================

def get_groq_client():
    """
    Create Groq client using
    API key stored in environment
    variable.
    """

    api_key = os.getenv(
        "GROQ_API_KEY"
    )

    if not api_key:

        raise ValueError(
            "GROQ_API_KEY not found."
        )

    return Groq(
        api_key=api_key
    )

    

# =====================================
# Call Groq LLM
# =====================================

def call_groq(prompt):
    """
    Send prompt to Groq model.
    """

    client = get_groq_client()

    response = (
        client.chat.completions.create(
            model="qwen/qwen3-32b",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.3
        )
    )

    content = (
    response
    .choices[0]
    .message
    .content
    )

    # Remove reasoning traces
    if "</think>" in content:

        content = (
            content
            .split("</think>")[-1]
            .strip()
        )

    return content
    



# =====================================
# Call OpenAI LLM
# =====================================

def call_openai(prompt):
    """
    Send prompt to OpenAI model.
    """

    api_key = os.getenv(
        "OPENAI_API_KEY"
    )

    if not api_key:

        raise ValueError(
            "OPENAI_API_KEY not found."
        )

    client = OpenAI(
        api_key=api_key
    )

    response = (
        client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.3
        )
    )

    content = (
    response
    .choices[0]
    .message
    .content
    )

    # Remove reasoning traces
    if "</think>" in content:

        content = (
            content
            .split("</think>")[-1]
            .strip()
        )

    return content
    


# =====================================
# Universal LLM Entry Point
# =====================================

def call_llm(prompt):
    """
    Try Groq first.
    Fallback to OpenAI.
    """

    try:

        return call_groq(
            prompt
        )

    except Exception:

        try:

            return call_openai(
                prompt
            )

        except Exception:

            raise Exception(
                "All LLM providers unavailable."
            )


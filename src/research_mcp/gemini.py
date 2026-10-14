"""Gemini client for research-mcp's direct google-genai callers.

The shell exports paid LLM keys only as <NAME>_METERED
(~/dotfiles/scripts/secret-env-policy.sh), and genai.Client() reads only the
standard names, so pass the key explicitly.
"""

import os

_KEY_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY_METERED", "GOOGLE_API_KEY_METERED")


def client():
    from google import genai

    key = next((os.environ[v] for v in _KEY_VARS if os.environ.get(v)), None)
    if not key:
        raise RuntimeError(f"no Gemini API key; set one of {', '.join(_KEY_VARS)}")
    return genai.Client(api_key=key)

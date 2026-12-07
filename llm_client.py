
import os
import time
import warnings

import requests
import mock_llm


MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05

# Count rate limits successfully recovered by retries.
RECOVERED_RATE_LIMITS = 0


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Send chat messages to the mock or configured live LLM endpoint.
    Retry HTTP 429 responses up to three times and return response text.
    """
    global RECOVERED_RATE_LIMITS

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    live_mode = os.getenv("LLM_MODE", "mock").lower() == "live"

    if live_mode:
        url = "https://openrouter.ai/api/v1/chat/completions"
        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY environment variable is missing."
            )

        post_request = requests.post
    else:
        url = mock_llm.URL
        api_key = "mock-token"
        post_request = mock_llm.post

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    for retry_number in range(4):
        response = post_request(
            url,
            headers=headers,
            json=payload,
            timeout=60 if live_mode else None,
        )

        if response.status_code == 200:
            response_data = response.json()

            choice = response_data["choices"][0]
            finish_reason = choice.get("finish_reason")

            if finish_reason == "length":
                warnings.warn(
                    "The model response was truncated because of max_tokens."
                )

            return choice["message"]["content"]

        if response.status_code == 429:
            if retry_number == 3:
                raise RuntimeError(
                    "Rate limit exceeded after 3 retries."
                )

            RECOVERED_RATE_LIMITS += 1
            time.sleep(BASE_DELAY * (2 ** retry_number))
            continue

        raise RuntimeError(
            f"LLM request failed: HTTP {response.status_code} - "
            f"{response.text}"
        )

    raise RuntimeError("LLM request failed unexpectedly.")

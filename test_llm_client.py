
import mock_llm
import llm_client
from llm_client import call_llm


def main():
    """Test the required mock LLM client behaviours."""

    # Test 1: Missing Authorization header
    mock_llm.reset()
    response = mock_llm.post(
        mock_llm.URL,
        headers={"Content-Type": "application/json"},
        json={}
    )
    print("Test 1 - Missing Authorization:", response.status_code)

    # Test 2: Wrong URL
    mock_llm.reset()
    response = mock_llm.post(
        "https://wrong-url.example.com",
        headers={
            "Authorization": "Bearer mock-token",
            "Content-Type": "application/json"
        },
        json={}
    )
    print("Test 2 - Wrong URL:", response.status_code)

    # Test 3: Token limit
    mock_llm.reset()
    call_llm(
        [{"role": "user", "content": "Explain customer churn."}],
        max_tokens=3
    )
    print("Test 3 - Token limit: Check warning above if truncated.")

    # Test 4: Conversation memory
    mock_llm.reset()
    alone = call_llm([
        {"role": "user", "content": "What is my name?"}
    ])
    print("Test 4A - Without history:", alone)

    mock_llm.reset()
    with_history = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        {"role": "user", "content": "What is my name?"}
    ])
    print("Test 4B - With history:", with_history)

    # Test 5: Rate-limit retry
    mock_llm.reset()
    llm_client.RECOVERED_RATE_LIMITS = 0

    for i in range(30):
        call_llm([
            {"role": "user", "content": f"Simple test call {i + 1}"}
        ])

    print("Test 5 - Successful calls:", 30)
    print(
        "Test 5 - Recovered rate limits:",
        llm_client.RECOVERED_RATE_LIMITS
    )


if __name__ == "__main__":
    main()

from concurrent.futures import ThreadPoolExecutor, as_completed
from uuid import uuid4

from agent import get_agent

THREADS = 5

# Build/get the cached agent once before starting concurrent requests.
agent = get_agent()

def test_conversation(i):
    thread_id = f"concurrency-test-{uuid4()}"
    marker = f"PRIVATE_TEST_MESSAGE_{i}_{uuid4().hex[:8]}"

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    # Invoke the actual LangGraph agent.
    response = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": f"Reply with exactly: {marker}"
                }
            ]
        },
        config=config
    )

    # Verify that this conversation has its own checkpoint.
    state = agent.get_state(config)
    messages = state.values.get("messages", [])

    saved = any(
        marker in str(message.content)
        for message in messages
        if hasattr(message, "content")
    )

    if not saved:
        raise AssertionError(
            f"Checkpoint missing for thread {thread_id}"
        )

    return thread_id, marker, saved


if __name__ == "__main__":
    print("Starting concurrent LangGraph test...")

    with ThreadPoolExecutor(max_workers=THREADS) as executor:
        futures = [
            executor.submit(test_conversation, i)
            for i in range(THREADS)
        ]

        for future in as_completed(futures):
            try:
                thread_id, marker, saved = future.result()
                print(f"✅ {thread_id}: checkpoint verified")
            except Exception as e:
                print(f"❌ Test failed: {e}")

    print("Test completed.")
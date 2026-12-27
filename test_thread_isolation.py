from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

from database import init_db
from tools import remember_this, recall_memory

init_db()

THREADS = 10
ITERATIONS = 5

barrier = Barrier(THREADS)


def test_thread(thread_number):
    thread_id = f"test-{uuid4()}"
    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    # Start all threads together to simulate concurrent requests.
    barrier.wait()

    expected_memories = []

    for i in range(ITERATIONS):
        memory = f"PRIVATE_MEMORY_THREAD_{thread_number}_{i}"
        expected_memories.append(memory)

        remember_this.invoke(
            {"memory": memory},
            config=config
        )

    result = recall_memory.invoke(
        {"query": "all my saved memories"},
        config=config
    )

    for memory in expected_memories:
        if memory not in result:
            return False, thread_number, memory, result

    # Ensure no other thread's memory leaked into this thread.
    for other_thread in range(THREADS):
        if other_thread == thread_number:
            continue

        for i in range(ITERATIONS):
            leaked_memory = f"PRIVATE_MEMORY_THREAD_{other_thread}_{i}"

            if leaked_memory in result:
                return False, thread_number, leaked_memory, result

    return True, thread_number, None, None


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=THREADS) as executor:
        results = list(executor.map(test_thread, range(THREADS)))

    failures = [result for result in results if not result[0]]

    if failures:
        print("❌ THREAD ISOLATION TEST FAILED")
        for failure in failures:
            print(failure)
    else:
        print("✅ THREAD ISOLATION TEST PASSED")
        print(f"Tested {THREADS} concurrent threads.")
        print(f"Each thread saved and retrieved {ITERATIONS} private memories.")
        print("No cross-thread memory leakage detected.")
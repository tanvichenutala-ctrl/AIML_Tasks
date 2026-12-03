import asyncio
import time


async def fake_llm_call(call_number: int, delay: float = 1.0) -> str:
    """Simulate network waiting without calling an external service."""
    await asyncio.sleep(delay)
    return f"simulated response {call_number}"


async def run_sequential(count: int = 5) -> tuple[list[str], float]:
    started = time.perf_counter()
    results = []
    for number in range(1, count + 1):
        results.append(await fake_llm_call(number))
    return results, time.perf_counter() - started


async def run_concurrent(count: int = 5) -> tuple[list[str], float]:
    started = time.perf_counter()
    results = await asyncio.gather(
        *(fake_llm_call(number) for number in range(1, count + 1))
    )
    return results, time.perf_counter() - started


async def main() -> None:
    sequential_results, sequential_time = await run_sequential()
    concurrent_results, concurrent_time = await run_concurrent()

    print(f"Sequential: {sequential_results} ({sequential_time:.2f}s)")
    print(f"Concurrent: {concurrent_results} ({concurrent_time:.2f}s)")
    print("Timing varies by machine; compare the measured results.")


if __name__ == "__main__":
    asyncio.run(main())

import asyncio
import time

import httpx


URLS = [
    f"https://jsonplaceholder.typicode.com/posts/{number}"
    for number in range(1, 19)
] + [
    "https://invalid.example.com",
    "https://httpbin.org/delay/6",
]

TIMEOUT_SECONDS = 5
MAX_CONCURRENT_REQUESTS = 5


def fetch_sequential(urls: list[str]) -> tuple[dict[str, str], float]:
    results: dict[str, str] = {}
    started = time.perf_counter()

    with httpx.Client(timeout=TIMEOUT_SECONDS) as client:
        for url in urls:
            try:
                response = client.get(url)
                response.raise_for_status()
                results[url] = f"Success ({response.status_code})"
            except httpx.HTTPError as error:
                results[url] = f"Failure: {type(error).__name__}: {error}"

    elapsed = time.perf_counter() - started
    return results, elapsed


async def fetch_one(
    client: httpx.AsyncClient,
    url: str,
    semaphore: asyncio.Semaphore,
) -> tuple[str, str]:
    async with semaphore:
        try:
            response = await client.get(url)
            response.raise_for_status()
            return url, f"Success ({response.status_code})"
        except httpx.HTTPError as error:
            return url, f"Failure: {type(error).__name__}: {error}"


async def fetch_concurrent(urls: list[str]) -> tuple[dict[str, str], float]:
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    started = time.perf_counter()
    timeout = httpx.Timeout(TIMEOUT_SECONDS)

    async with httpx.AsyncClient(timeout=timeout) as client:
        requests = [fetch_one(client, url, semaphore) for url in urls]
        completed = await asyncio.gather(*requests)

    elapsed = time.perf_counter() - started
    return dict(completed), elapsed


def print_results(title: str, results: dict[str, str], elapsed: float) -> None:
    print(f"\n{title}")
    print(f"Execution time: {elapsed:.2f} seconds")
    for url, result in results.items():
        print(f"{url}: {result}")


async def main() -> None:
    sequential_results, sequential_time = fetch_sequential(URLS)
    concurrent_results, concurrent_time = await fetch_concurrent(URLS)

    print_results("Sequential fetching", sequential_results, sequential_time)
    print_results("Concurrent fetching", concurrent_results, concurrent_time)

    print("\nComparison")
    print(f"Sequential: {sequential_time:.2f} seconds")
    print(f"Concurrent: {concurrent_time:.2f} seconds")
    if concurrent_time > 0:
        print(f"Speed-up: {sequential_time / concurrent_time:.2f}x")


if __name__ == "__main__":
    asyncio.run(main())

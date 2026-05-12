"""Benchmark test — runs 15 representative questions through the multi-agent pipeline."""

import asyncio
import json
import time
import httpx

API = "http://localhost:8000"

QUESTIONS = [
    ("What products are most commonly bought together?", "market_basket"),
    ("Where should we open a new store based on demographics and competition?", "huff_gravity"),
    ("What is the demand forecast for the next 90 days?", "predictive"),
    ("What is the optimal pricing for our product bundles?", "pricing"),
    ("How can we segment our stores into operational clusters?", "clustering"),
    ("What are the top customer complaints from reviews?", "nlp_sentiment"),
    ("What are our competitors doing in grocery delivery?", "web_intel"),
    ("What would happen to our margins if inflation hits 15%?", "strategy_scenario"),
    ("Which customers are at highest risk of churning?", "predictive"),
    ("What is the price elasticity of our top products?", "pricing"),
    ("What new trends are emerging on social media for our category?", "web_intel"),
    ("What anomalies were detected in transactions in the last 24 hours?", "predictive"),
    ("Which products generate the most impulse purchases?", "market_basket"),
    ("What is the cannibalization risk if we open near our existing store?", "huff_gravity"),
    ("What would happen if Amazon launches a competing product tomorrow?", "strategy_scenario"),
]


async def run_question(client: httpx.AsyncClient, question: str, expected_intent: str, idx: int):
    """Send a question and collect SSE results."""
    result = {
        "idx": idx,
        "question": question[:60],
        "expected_intent": expected_intent,
        "actual_intent": "",
        "steps_completed": 0,
        "status": "error",
        "error": "",
        "duration_s": 0,
    }

    start = time.time()
    try:
        # POST to create session
        res = await client.post(f"{API}/api/chat", json={"message": question}, timeout=10)
        if res.status_code != 200:
            result["error"] = f"POST failed: {res.status_code}"
            return result

        session_id = res.json()["session_id"]

        # Consume SSE stream
        events = []
        async with client.stream("GET", f"{API}/api/stream/{session_id}", timeout=90) as stream:
            async for line in stream.aiter_lines():
                if line.startswith("event:"):
                    event_type = line[7:].strip()
                elif line.startswith("data:"):
                    try:
                        data = json.loads(line[5:].strip())
                    except json.JSONDecodeError:
                        continue

                    if event_type == "node_event":
                        events.append(data)
                        # Extract intent from orchestrator complete event
                        if data.get("node") == "orchestrator" and data.get("status") == "complete":
                            result["actual_intent"] = data.get("data", {}).get("intent", "")
                    elif event_type == "result":
                        result["status"] = "success" if data.get("confidence", 0) > 0 else "error"
                        if result["status"] == "error" and data.get("insight_cards"):
                            card = data["insight_cards"][0]
                            result["error"] = card.get("title", "")[:50]
                    elif event_type == "done":
                        break
                    elif event_type == "error":
                        result["error"] = data.get("message", "")[:80]
                        result["status"] = "error"
                        break

        result["steps_completed"] = sum(1 for e in events if e.get("status") == "complete")

    except httpx.ReadTimeout:
        result["error"] = "TIMEOUT (90s)"
    except Exception as e:
        result["error"] = str(e)[:80]

    result["duration_s"] = round(time.time() - start, 1)
    return result


async def main():
    print(f"\n{'='*90}")
    print(f"  BI MULTI-AGENT PIPELINE BENCHMARK — {len(QUESTIONS)} questions")
    print(f"{'='*90}\n")

    async with httpx.AsyncClient() as client:
        # Check health
        try:
            health = await client.get(f"{API}/health", timeout=5)
            print(f"  API Status: {health.json()}\n")
        except Exception as e:
            print(f"  API OFFLINE: {e}")
            return

        results = []
        for i, (question, intent) in enumerate(QUESTIONS):
            print(f"  [{i+1:2d}/{len(QUESTIONS)}] {question[:55]}...", end=" ", flush=True)
            r = await run_question(client, question, intent, i + 1)
            results.append(r)

            status_icon = "✓" if r["status"] == "success" else "✗"
            print(f"{status_icon} {r['actual_intent']:16s} {r['steps_completed']} steps  {r['duration_s']:5.1f}s  {r['error'][:30]}")

    # Summary
    print(f"\n{'='*90}")
    print(f"  SUMMARY")
    print(f"{'='*90}")
    success = sum(1 for r in results if r["status"] == "success")
    print(f"  Passed: {success}/{len(results)} ({success/len(results)*100:.0f}%)")
    print(f"  Failed: {len(results)-success}/{len(results)}")
    print(f"  Avg duration: {sum(r['duration_s'] for r in results)/len(results):.1f}s")
    print()

    # Intent accuracy
    correct_intents = sum(1 for r in results if r["actual_intent"] == r["expected_intent"])
    print(f"  Intent accuracy: {correct_intents}/{len(results)} ({correct_intents/len(results)*100:.0f}%)")
    print()

    # Failures detail
    failures = [r for r in results if r["status"] != "success"]
    if failures:
        print(f"  FAILURES:")
        for r in failures:
            print(f"    [{r['idx']:2d}] {r['question'][:50]} — {r['error'][:60]}")
    print()


if __name__ == "__main__":
    asyncio.run(main())

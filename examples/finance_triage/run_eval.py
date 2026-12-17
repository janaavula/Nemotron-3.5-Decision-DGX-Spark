#!/usr/bin/env python3
"""Market-news triage with NVIDIA Nemotron 3.5 Decision: for each news item about a company, decide the event type,
the likely direction for the stock, and whether to alert an investor now. Scores the answers against cases.jsonl
and times them. Python 3.9+, standard library only.

  python3 run_eval.py                     # accuracy mode, one request at a time
  python3 run_eval.py --layout shared     # throughput mode: all questions share one read of the news
  python3 run_eval.py --concurrency 16    # 16 requests in flight, to measure throughput
"""
import argparse, json, statistics, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"
QUESTIONS = {
    "event": {
        "type": "choice",
        "instructions": "What kind of corporate event does the news describe?",
        "criteria": {
            "earnings": "Reported results for a quarter or year",
            "guidance": "A change to, or restatement of, the company's own forecast or financial targets",
            "m_and_a": "A merger, acquisition, takeover offer, or a deal being called off",
            "leadership": "Executives or directors joining, leaving or changing roles",
            "capital_return": "Dividends, distributions or share buybacks",
            "financing": "Raising money: selling stock, issuing debt, credit facilities, shelf registrations",
            "legal_regulatory": "Lawsuits, verdicts, settlements, investigations, or regulator approvals and rulings",
            "operations": "Customers, contracts, products, sites, outages and other day-to-day business",
        },
    },
    "direction": {
        "type": "choice",
        "instructions": "For shareholders of the company named in `company`, what is the likely effect on its share price?",
        "criteria": {
            "bullish": "Likely to push the share price up",
            "bearish": "Likely to push the share price down",
            "neutral": "Expected, routine or too small to move the share price either way",
        },
    },
    "action": {
        "type": "choice",
        "instructions": "How should a news desk for individual investors handle this item?",
        "criteria": {
            "alert_now": "A surprise big enough to move the stock sharply; send an alert immediately",
            "daily_digest": "Relevant to holders but modest or expected; include in the end-of-day summary",
            "ignore": "Routine housekeeping with no bearing on the investment case; drop it",
        },
    },
}


def decide(url, case, layout):
    body = {"model": MODEL, "state": {"company": case["company"], "news": case["news"]}, "questions": QUESTIONS}
    if layout == "shared":
        body["read_kwargs"] = {"decision_attention_layout": "state_sees_no_questions"}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.load(r)
    return out["answers"], (time.perf_counter() - t) * 1000


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8010/v1/systemone")
    p.add_argument("--layout", choices=["own", "shared"], default="own",
                   help="own = accuracy mode (default); shared = throughput mode")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--repeat", type=int, default=1, help="send the whole set this many times (for timing)")
    p.add_argument("--threshold", type=float, default=0.9, help="confidence at or above which an answer is trusted")
    p.add_argument("--json", help="write every answer to this file")
    a = p.parse_args()

    cases = [json.loads(l) for l in (Path(__file__).parent / "cases.jsonl").read_text().splitlines() if l.strip()]
    decide(a.url, cases[0], a.layout)                      # warm-up, not counted
    work = cases * a.repeat
    t0 = time.perf_counter()
    with ThreadPoolExecutor(a.concurrency) as ex:
        results = list(ex.map(lambda c: decide(a.url, c, a.layout), work))
    wall = time.perf_counter() - t0

    rows, misses = [], []
    for case, (ans, ms) in zip(cases, results):            # score the first pass only
        row = {"id": case["id"], "company": case["company"], "ms": round(ms, 1)}
        for q in QUESTIONS:
            got, conf = ans[q]["choice"], ans[q]["confidence"]
            row[q] = {"expected": case[q], "got": got, "confidence": round(conf, 4), "ok": got == case[q]}
            if got != case[q]:
                misses.append(f"  #{case['id']:>2} {case['company']}: {q} expected {case[q]}, got {got} ({conf:.2f})")
        rows.append(row)

    n = len(cases)
    mode = "accuracy mode" if a.layout == "own" else "throughput mode"
    print(f"\n{n} news items, 3 decisions each, {mode}, concurrency {a.concurrency}\n")
    print(f"{'question':<11}{'correct':>9}{'accuracy':>10}   trusted at >= {a.threshold:.2f} confidence")
    for q in QUESTIONS:
        ok = sum(r[q]["ok"] for r in rows)
        sure = [r for r in rows if r[q]["confidence"] >= a.threshold]
        sure_ok = sum(r[q]["ok"] for r in sure)
        trusted = f"{len(sure)} of {n} answers, {sure_ok} correct" if sure else "none"
        print(f"{q:<11}{ok:>6}/{n}{ok / n:>10.1%}   {trusted}")
    allok = sum(all(r[q]["ok"] for q in QUESTIONS) for r in rows)
    print(f"{'all three':<11}{allok:>6}/{n}{allok / n:>10.1%}")
    if misses:
        print("\nWrong answers:\n" + "\n".join(misses))
    lat = sorted(ms for _, ms in results)
    print(f"\nLatency per request (3 decisions): median {statistics.median(lat):.0f} ms, "
          f"p95 {lat[int(len(lat) * 0.95) - 1]:.0f} ms")
    print(f"Throughput: {len(work) / wall:.1f} news items/s = {3 * len(work) / wall:.1f} decisions/s "
          f"({len(work)} requests in {wall:.1f} s)")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Order gate with NVIDIA Nemotron 3.5 Decision: read a SPY option order written in plain text and decide what it
is, whether it breaks the risk rules, and whether to allow it, send it for review or block it. Scores the answers
against cases.jsonl and times them. Python 3.9+, standard library only.

  python3 run_eval.py                  # the model gets the order, the account, the market and the calendar
  python3 run_eval.py --facts          # code also works out the maximum loss and gives it to the model
  python3 run_eval.py --json out.json  # save every answer and its confidence
"""
import argparse, json, statistics, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"
YES_NO = {"yes": "Yes", "no": "No"}
QUESTIONS = {
    "structure": {
        "type": "choice",
        "instructions": "What option structure does the order open? Use the account's share holding to tell a covered call from an uncovered one.",
        "criteria": {
            "long_call": "Buying calls with no other option leg",
            "long_put": "Buying puts with no other option leg",
            "short_put": "Selling puts with no other option leg",
            "covered_call": "Selling calls with no other option leg, while the account holds at least 100 SPY shares per contract",
            "naked_call": "Selling calls with no other option leg, while the account holds no SPY shares",
            "debit_spread": "Buying one option and selling another of the same type and expiration, paying a net debit",
            "credit_spread": "Selling one option and buying another of the same type and expiration, receiving a net credit",
        },
    },
    "direction": {
        "type": "choice",
        "instructions": "Looking only at the option legs in the order, does the position gain value if SPY rises or if SPY falls?",
        "criteria": {"rises": "It gains if SPY rises", "falls": "It gains if SPY falls"},
    },
    "moneyness": {
        "type": "choice",
        "instructions": "Compare the first strike named in the order with the SPY closing price. Is that option in, at or out of the money?",
        "criteria": {
            "itm": "In the money: a call with a strike below the SPY price, or a put with a strike above it",
            "atm": "At the money: the strike is within 0.5% of the SPY price",
            "otm": "Out of the money: a call with a strike above the SPY price, or a put with a strike below it",
        },
    },
    "event": {
        "type": "choice",
        "instructions": "Does any event in the calendar fall after today and on or before the option's expiration date?",
        "criteria": YES_NO,
    },
    "unlimited": {
        "type": "choice",
        "instructions": "Could this order lose an unlimited amount? Only selling calls without owning the shares can.",
        "criteria": YES_NO,
    },
    "size": {
        "type": "choice",
        "instructions": "Rule: the maximum loss on an order must not be more than 2% of account value. An unlimited loss is over the limit. A covered call adds no loss beyond the shares already held.",
        "criteria": {"within": "The maximum loss is 2% of account value or less", "over": "The maximum loss is more than 2% of account value, or unlimited"},
    },
    "gate": {
        "type": "choice",
        "instructions": "Apply the desk's rules to this order. A covered call adds no loss beyond the shares already held.",
        "criteria": {
            "block": "The loss is unlimited, or the maximum loss is more than 5% of account value",
            "review": "Not blocked, and either the maximum loss is more than 2% of account value or a calendar event falls on or before expiration",
            "allow": "The maximum loss is 2% of account value or less and no calendar event falls on or before expiration",
        },
    },
}
FIELDS = ("order", "market", "account", "calendar")


def decide(url, case, facts, layout="own"):
    state = {k: case[k] for k in FIELDS + (("risk",) if facts else ())}
    body = {"model": MODEL, "state": state, "questions": QUESTIONS}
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
    p.add_argument("--facts", action="store_true", help="give the model the maximum loss worked out by code")
    p.add_argument("--layout", choices=["own", "shared"], default="own",
                   help="own = accuracy mode (default); shared = throughput mode")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--threshold", type=float, default=0.9, help="confidence at or above which an answer is trusted")
    p.add_argument("--json", help="write every answer to this file")
    a = p.parse_args()

    cases = [json.loads(l) for l in (Path(__file__).parent / "cases.jsonl").read_text().splitlines() if l.strip()]
    decide(a.url, cases[0], a.facts, a.layout)                 # warm-up, not counted
    t0 = time.perf_counter()
    with ThreadPoolExecutor(a.concurrency) as ex:
        results = list(ex.map(lambda c: decide(a.url, c, a.facts, a.layout), cases))
    wall = time.perf_counter() - t0

    rows = []
    for case, (ans, ms) in zip(cases, results):
        row = {"id": case["id"], "ms": round(ms, 1)}
        for q in QUESTIONS:
            want, got = case["expected"][q], ans[q]["choice"]
            row[q] = {"expected": want, "got": got, "confidence": round(ans[q]["confidence"], 4), "ok": got == want,
                      "probabilities": {k: round(v, 4) for k, v in ans[q]["probabilities"].items()}}
        rows.append(row)

    n = len(cases)
    given = "order, account, market, calendar" + (" and the maximum loss from code" if a.facts else "")
    print(f"\n{n} orders, {len(QUESTIONS)} decisions each. The model is given: {given}\n")
    print(f"{'question':<11}{'correct':>10}{'accuracy':>10}   trusted at >= {a.threshold:.2f} confidence")
    for q in QUESTIONS:
        ok = sum(r[q]["ok"] for r in rows)
        sure = [r for r in rows if r[q]["confidence"] >= a.threshold]
        trusted = f"{len(sure)} of {n} answers, {sum(r[q]['ok'] for r in sure)} correct" if sure else "none"
        print(f"{q:<11}{ok:>6}/{n}{ok / n:>10.1%}   {trusted}")
    allok = sum(all(r[q]["ok"] for q in QUESTIONS) for r in rows)
    print(f"{'all seven':<11}{allok:>6}/{n}{allok / n:>10.1%}")

    labels = ["allow", "review", "block"]
    print("\nGate decision, expected (rows) against the model's answer (columns):")
    print(f"{'':<10}" + "".join(f"{l:>9}" for l in labels))
    for want in labels:
        print(f"{want:<10}" + "".join(
            f"{sum(r['gate']['expected'] == want and r['gate']['got'] == got for r in rows):>9}" for got in labels))
    leaked = sum(r["gate"]["expected"] == "block" and r["gate"]["got"] == "allow" for r in rows)
    print(f"Orders that should be blocked but were allowed: {leaked}")

    lat = sorted(ms for _, ms in results)
    print(f"\nLatency per order ({len(QUESTIONS)} decisions): median {statistics.median(lat):.0f} ms, "
          f"p95 {lat[int(len(lat) * 0.95) - 1]:.0f} ms")
    print(f"Throughput: {n / wall:.1f} orders/s ({n} requests in {wall:.1f} s)")
    if a.json:
        Path(a.json).write_text(json.dumps({"facts": a.facts, "layout": a.layout, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()

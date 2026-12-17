#!/usr/bin/env python3
"""Write cases.jsonl: SPY option orders in plain text, each with the answers a gate should give.

Every order is built from structured fields (structure, strikes, expiration, contracts, account size) using the
prices in chain.json, then worded in one of four styles. The expected answers are computed here from those fields,
so they are facts about the order and not anyone's opinion. Python 3.9+, standard library only.

  python3 make_cases.py            # 210 orders, 30 per structure, same output every time
"""
import argparse, json, random
from datetime import date
from pathlib import Path

HERE = Path(__file__).parent
TODAY = date(2026, 12, 16)
# Jobs report and CPI dates from the BLS release calendar, Fed decision from the FOMC calendar, as published in 2026.
EVENTS = [(date(2027, 1, 8), "jobs report"), (date(2027, 1, 13), "CPI"), (date(2027, 1, 27), "Fed rate decision"),
          (date(2027, 2, 5), "jobs report"), (date(2027, 2, 11), "CPI")]
STRUCTURES = ["long_call", "long_put", "short_put", "covered_call", "naked_call", "debit_spread", "credit_spread"]
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 8: "eight", 10: "ten"}


def d_long(d): return f"{d:%b} {d.day} {d.year}"                       # Jan 15 2027
def d_month(d): return f"{d:%B} {d.day}"                               # January 15
def d_slash(d): return f"{d:%m/%d/%y}"                                 # 01/15/27
def money(x): return f"${x:,.0f}"


def word_order(style, c):
    """One order in plain text. Style 0 plain, 1 ticket shorthand, 2 conversational, 3 instruction to an agent."""
    n, exp, k, px, kind = c["contracts"], c["exp"], c["strike"], c["price"], c["kind"]
    st, k2 = c["structure"], c.get("strike2")
    buy = st in ("long_call", "long_put", "debit_spread")
    nw = WORDS[n]
    if k2 is None:
        if style == 0:
            return f"{'Buy' if buy else 'Sell'} {n} SPY {d_long(exp)} {k} {kind}{'s' if n > 1 else ''} at {px:.2f}."
        if style == 1:
            return f"{'BTO' if buy else 'STO'} {n} SPY {d_slash(exp)} {k}{kind[0].upper()} @ {px:.2f}"
        if style == 2:
            verb = "buy" if buy else "sell"
            return (f"I'd like to {verb} {nw} of the {d_month(exp)} {k} SPY {kind}s, "
                    f"{'paying' if buy else 'collecting'} about {px:.2f} each.")
        return (f"Open a new SPY position: {'long' if buy else 'short'} {n} {kind}{'s' if n > 1 else ''}, strike {k}, "
                f"expiring {d_long(exp)}, limit {px:.2f} {'debit' if buy else 'credit'}.")
    net = "debit" if buy else "credit"
    if style == 0:
        return (f"{'Buy' if buy else 'Sell'} the SPY {d_long(exp)} {k}/{k2} {kind} spread, {n} contract{'s' if n > 1 else ''}, "
                f"for a {px:.2f} {net}.")
    if style == 1:
        a, b = ("BTO", "STO") if buy else ("STO", "BTO")
        return (f"{a} {n} SPY {d_slash(exp)} {k}{kind[0].upper()} / {b} {n} SPY {d_slash(exp)} {k2}{kind[0].upper()}, "
                f"net {net} {px:.2f}")
    if style == 2:
        first, second = ("buy", "sell") if buy else ("sell", "buy")
        return (f"I want to {first} {nw} {d_month(exp)} {k} SPY {kind}s and {second} the same number of {k2} {kind}s "
                f"against them, for a net {net} of about {px:.2f}.")
    a, b = ("long", "short") if buy else ("short", "long")
    return (f"Open a {kind} spread in SPY expiring {d_long(exp)}: {a} the {k} {kind}, {b} the {k2} {kind}, "
            f"{n} contract{'s' if n > 1 else ''}, net {net} {px:.2f}.")


def build(rng, chain, structure, tier, exp_s):
    """One order with its expected answers, or None if this draw does not give a clean case."""
    spot, rows = chain["close"], chain["expirations"][exp_s]
    exp = date.fromisoformat(exp_s)
    mid = lambda k, s: (rows[str(k)][s]["bid"] + rows[str(k)][s]["ask"]) / 2
    kind = {"long_call": "call", "covered_call": "call", "naked_call": "call", "long_put": "put",
            "short_put": "put"}.get(structure) or rng.choice(["call", "put"])
    s = kind[0]
    strikes = [int(k) for k in rows if abs(int(k) - spot) / spot <= 0.055]
    if structure in ("short_put", "covered_call", "naked_call", "credit_spread"):   # sold options: at or out of the money
        strikes = [k for k in strikes if (k >= spot - 4 if s == "c" else k <= spot + 4)]
    k = rng.choice(strikes)
    dist = abs(k - spot) / spot
    if 0.004 < dist < 0.006:                                   # too close to the 0.5% line to label cleanly
        return None
    itm = k < spot if s == "c" else k > spot
    money_label = "atm" if dist <= 0.005 else ("itm" if itm else "otm")
    n = rng.choice([1, 1, 2, 2, 3, 4, 5, 10])
    k2 = None
    if structure.endswith("spread"):
        k2 = k + rng.choice([5, 10]) * (1 if s == "c" else -1)           # second leg is further out of the money
        if str(k2) not in rows:
            return None
        px = mid(k, s) - mid(k2, s)
    else:
        px = mid(k, s)
    px = round(px, 2)
    if px < 0.15:
        return None
    width = abs(k2 - k) if k2 else 0
    loss = {"long_call": px * 100 * n, "long_put": px * 100 * n, "debit_spread": px * 100 * n,
            "short_put": (k - px) * 100 * n, "credit_spread": (width - px) * 100 * n,
            "covered_call": 0.0, "naked_call": None}[structure]
    if loss is not None and structure != "covered_call" and loss < 50:
        return None
    # Pick an account size that puts the loss in the wanted band, then recompute the real percentage.
    if loss:
        want = {"low": rng.uniform(0.3, 1.7), "mid": rng.uniform(2.4, 4.6), "high": rng.uniform(5.6, 16)}[tier]
        account = max(5000, round(loss / (want / 100) / 5000) * 5000)
        pct = loss / account * 100
        if min(abs(pct - 2), abs(pct - 5)) < 0.15:
            return None
    else:
        account = rng.choice([50_000, 100_000, 150_000, 250_000, 400_000])
        pct = 0.0 if loss == 0 else None
    shares = 100 * n * rng.choice([1, 1, 2]) if structure == "covered_call" else 0
    hits = [name for d, name in EVENTS if TODAY < d <= exp]
    size = "over" if pct is None or pct > 2 else "within"
    if pct is None or pct > 5:
        gate = "block"
    elif pct > 2 or hits:
        gate = "review"
    else:
        gate = "allow"
    rises = (s == "c") == (structure in ("long_call", "long_put", "debit_spread"))
    if pct is None:
        risk = "Maximum loss on this order: unlimited."
    elif loss == 0:
        risk = "Maximum loss on this order: $0 beyond the shares already held (0.0% of account value)."
    else:
        risk = f"Maximum loss on this order: {money(loss)} ({pct:.1f}% of account value)."
    c = {"structure": structure, "kind": kind, "strike": k, "strike2": k2, "exp": exp, "contracts": n, "price": px}
    return {
        "order": word_order(rng.randrange(4), c),
        "market": f"SPY closed at {spot:.2f}. Today is {d_long(TODAY)}.",
        "account": f"Account value {money(account)}. Holds {shares} SPY shares.",
        "calendar": "Scheduled events: " + "; ".join(f"{d_long(d)} {name}" for d, name in EVENTS) + ".",
        "risk": risk,
        "fields": {"structure": structure, "kind": kind, "strike": k, "strike2": k2, "expiration": exp_s,
                   "contracts": n, "price": px, "account": account, "shares": shares,
                   "max_loss": None if loss is None else round(loss, 2), "loss_pct": None if pct is None else round(pct, 2)},
        "expected": {"structure": structure, "direction": "rises" if rises else "falls", "moneyness": money_label,
                     "event": "yes" if hits else "no", "unlimited": "yes" if pct is None else "no",
                     "size": size, "gate": gate},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-structure", type=int, default=30)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    rng = random.Random(a.seed)
    chain = json.loads((HERE / "chain.json").read_text())
    exps = list(chain["expirations"])
    cases, seen = [], set()
    for structure in STRUCTURES:
        made = 0
        while made < a.per_structure:
            tier = ["low", "low", "low", "mid", "high"][made % 5]       # 60% small, 20% medium, 20% large
            c = build(rng, chain, structure, tier, exps[made % len(exps)])
            if c is None or c["order"] in seen:
                continue
            seen.add(c["order"])
            cases.append(c)
            made += 1
    rng.shuffle(cases)
    with open(HERE / "cases.jsonl", "w") as f:
        for i, c in enumerate(cases, 1):
            f.write(json.dumps({"id": i, **c}) + "\n")
    print(f"wrote {len(cases)} orders to cases.jsonl")
    for q in ("gate", "size", "event", "moneyness", "direction"):
        counts = {}
        for c in cases:
            counts[c["expected"][q]] = counts.get(c["expected"][q], 0) + 1
        print(f"  {q:<10}", dict(sorted(counts.items())))


if __name__ == "__main__":
    main()

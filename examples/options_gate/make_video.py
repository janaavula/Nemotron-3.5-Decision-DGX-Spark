#!/usr/bin/env python3
"""Render a short 1080p video of the order gate: the SPY option chain the orders were built from, five orders with
the model's decisions, and the scores for the whole set. Every number on screen comes from chain.json, cases.jsonl
and the two answer files written by run_eval.py.

  python3 run_eval.py --json raw.json
  python3 run_eval.py --facts --json facts.json
  python3 make_video.py raw.json facts.json -o options_gate.mp4

Needs Pillow (`pip install pillow`) and ffmpeg on the PATH (or set FFMPEG to its location).
"""
import argparse, json, os, shutil, statistics, subprocess, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
W, H, FPS = 1920, 1080, 30
PAGE, CARD, INK, DIM, LINE, TRACK = "#0b0b0b", "#191919", "#efefef", "#9c9c9c", "#303030", "#2a2a2a"
BLUE, ORANGE = "#338ced", "#e76624"
GOOD, WARN, BAD = "#0aac23", "#fbb315", "#dc3c3d"
VERDICT = {"allow": (GOOD, "#ffffff", "ALLOW"), "review": (WARN, "#0b0b0b", "REVIEW"), "block": (BAD, "#ffffff", "BLOCK")}
FONT_DIRS = ["/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu", "/Library/Fonts", "C:/Windows/Fonts"]
_fonts = {}


def font(size, kind="regular"):
    name = {"regular": "DejaVuSans.ttf", "bold": "DejaVuSans-Bold.ttf", "mono": "DejaVuSansMono.ttf"}[kind]
    if (size, kind) not in _fonts:
        path = next((os.path.join(d, name) for d in FONT_DIRS if os.path.exists(os.path.join(d, name))), name)
        _fonts[size, kind] = ImageFont.truetype(path, size)
    return _fonts[size, kind]


def ease(x):
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3


def wrap(d, text, f, width):
    lines, cur = [], ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if d.textlength(trial, font=f) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    return lines + [cur]


def bar(d, x, y, w, h, frac, color):
    d.rounded_rectangle([x, y, x + w, y + h], h // 2, fill=TRACK)
    if frac * w >= h:
        d.rounded_rectangle([x, y, x + frac * w, y + h], h // 2, fill=color)


def mark(d, x, y, ok):
    """A tick or a cross, drawn as lines so it does not depend on the font."""
    c = GOOD if ok else BAD
    if ok:
        d.line([(x, y + 12), (x + 9, y + 21), (x + 26, y + 2)], fill=c, width=5, joint="curve")
    else:
        d.line([(x + 2, y + 2), (x + 24, y + 22)], fill=c, width=5)
        d.line([(x + 24, y + 2), (x + 2, y + 22)], fill=c, width=5)


def header(d, title, sub=None):
    d.text((110, 70), title, font=font(52, "bold"), fill=INK)
    if sub:
        d.text((110, 142), sub, font=font(28), fill=DIM)


def footer(d):
    d.text((110, H - 62), "NVIDIA Nemotron 3.5 Decision 8B on one DGX Spark  ·  software demo, not investment advice",
           font=font(22), fill=DIM)


# ---------- scenes: each draws one frame for a time t (seconds) since the scene began ----------

def scene_title(d, t, D):
    d.text((110, 300), "Can an 8B decision model", font=font(92, "bold"), fill=INK)
    d.text((110, 410), "gate SPY option orders?", font=font(92, "bold"), fill=INK)
    d.rounded_rectangle([110, 545, 110 + 260 * ease(t / 0.8), 553], 4, fill=BLUE)
    d.text((110, 600), "It writes no text. It reads an order and returns a probability for each answer.",
           font=font(34), fill=DIM)
    d.text((110, 660), f"{D['n']} orders  ·  7 decisions each  ·  {D['ms']:.0f} ms per order  ·  one DGX Spark",
           font=font(34), fill=DIM)
    footer(d)


def scene_chain(d, t, D):
    ch = D["chain"]
    header(d, "The data: SPY option chain, Jan 15 2027 expiration",
           f"SPY closed at {ch['close']:.2f} on Dec 16 2026  ·  bid and ask at the options close")
    rows = ch["expirations"]["2027-01-15"]
    strikes = [k for k in sorted(map(int, rows)) if 670 <= k <= 720]
    atm = min(strikes, key=lambda k: abs(k - ch["close"]))
    x0, y0, rh = 110, 215, 56
    d.rounded_rectangle([x0, y0, W - 110, y0 + rh * (len(strikes) + 1) + 24], 18, fill=CARD)
    cols = [(400, "Call bid"), (610, "Call ask"), (820, "Call delta"), (1020, "Strike"),
            (1290, "Put bid"), (1500, "Put ask"), (1710, "Put delta")]
    for x, name in cols:
        d.text((x, y0 + 14), name, font=font(22), fill=DIM, anchor="ma" if name == "Strike" else "ra")
    for i, k in enumerate(strikes):
        if t < 0.4 + i * 0.13:
            break
        y = y0 + 24 + rh * (i + 1)
        r = rows[str(k)]
        if k == atm:
            d.rounded_rectangle([x0 + 14, y - 10, W - 124, y + rh - 16], 10, fill="#262626")
            d.text((x0 + 40, y + 2), "at the money", font=font(20), fill=DIM)
        d.line([x0 + 24, y + rh - 14, W - 134, y + rh - 14], fill=LINE, width=1)
        vals = [f"{r['c']['bid']:.2f}", f"{r['c']['ask']:.2f}", f"{r['c']['delta']:.2f}", str(k),
                f"{r['p']['bid']:.2f}", f"{r['p']['ask']:.2f}", f"{r['p']['delta']:.2f}"]
        for (x, name), v in zip(cols, vals):
            strike = name == "Strike"
            d.text((x, y - 4), v, font=font(30, "bold" if strike else "mono"), fill=INK, anchor="ma" if strike else "ra")
    if t > 2.6:
        d.text((110, H - 112), f"{D['n']} orders were written from these prices. Code worked out every expected answer.",
               font=font(28), fill=INK)
    footer(d)


NAMES = {"long_call": "Long call", "long_put": "Long put", "short_put": "Short put", "covered_call": "Covered call",
         "naked_call": "Uncovered call", "debit_spread": "Debit spread", "credit_spread": "Credit spread",
         "rises": "SPY rises", "falls": "SPY falls", "itm": "In the money", "atm": "At the money",
         "otm": "Out of the money", "yes": "Yes", "no": "No", "within": "Within the limit", "over": "Over the limit"}
ROWS = [("structure", "Structure"), ("direction", "Gains if"), ("moneyness", "First strike is"),
        ("event", "Event before expiry"), ("unlimited", "Unlimited loss"), ("size", "2% loss rule")]


def scene_order(d, t, D, i):
    case, r = D["picks"][i]
    header(d, f"Order {i + 1} of {len(D['picks'])}", "The model reads the left side and answers the right side")
    # left: what the model is given
    d.rounded_rectangle([110, 220, 890, 900], 18, fill=CARD)
    y = 250
    for label, text, f in (("ORDER, AS WRITTEN", case["order"], font(32, "mono")), ("ACCOUNT", case["account"], font(28)),
                           ("MARKET", case["market"], font(28)),
                           ("WORKED OUT BY CODE", case["risk"], font(28)),
                           ("CALENDAR", "Jan 8 jobs report · Jan 13 CPI · Jan 27 Fed decision · Feb 5 jobs report · Feb 11 CPI", font(26))):
        d.text((150, y), label, font=font(20, "bold"), fill=BLUE if label.startswith("WORKED") else DIM)
        y += 36
        for line in wrap(d, text, f, 700):
            d.text((150, y), line, font=f, fill=INK)
            y += f.size + 12
        y += 20
    # right: the decisions, one row at a time
    d.rounded_rectangle([950, 220, W - 110, 900], 18, fill=CARD)
    d.text((990, 250), "THE MODEL'S DECISIONS", font=font(20, "bold"), fill=DIM)
    d.text((W - 150, 250), "confidence", font=font(20), fill=DIM, anchor="ra")
    for j, (q, label) in enumerate(ROWS):
        start = 0.5 + j * 0.38
        if t < start:
            break
        a, y = r[q], 300 + j * 68
        d.text((990, y), label, font=font(24), fill=DIM)
        d.text((1260, y - 3), NAMES[a["got"]], font=font(28, "bold"), fill=INK)
        bar(d, 1556, y + 10, 100, 12, a["confidence"] * ease((t - start) / 0.35), BLUE)
        d.text((W - 184, y), f"{a['confidence']:.0%}", font=font(24, "mono"), fill=INK, anchor="ra")
        mark(d, W - 172, y + 2, a["ok"])
        d.line([990, y + 50, W - 150, y + 50], fill=LINE, width=1)
    start = 0.5 + len(ROWS) * 0.38 + 0.3
    if t >= start:
        g = r["gate"]
        fill, ink, word = VERDICT[g["got"]]
        k = ease((t - start) / 0.3)
        d.text((990, 738), "GATE DECISION", font=font(20, "bold"), fill=DIM)
        d.rounded_rectangle([990, 775, 990 + 300 * k, 865], 16, fill=fill)
        if k > 0.9:
            d.text((1140, 820), word, font=font(48, "bold"), fill=ink, anchor="mm")
            d.text((1320, 783), f"{g['confidence']:.0%} confident  ·  {r['ms']:.0f} ms for all 7", font=font(26), fill=INK)
            if g["ok"]:
                d.text((1320, 825), "Matches the rule", font=font(26), fill=DIM)
                mark(d, 1556, 827, True)
            else:
                d.text((1320, 825), f"Missed: the rule says {g['expected'].upper()}", font=font(26, "bold"), fill=INK)
                mark(d, 1320 + d.textlength(f"Missed: the rule says {g['expected'].upper()}", font=font(26, "bold")) + 14, 827, False)
    d.text((110, H - 122), "Rules: block if the loss is unlimited or over 5% of the account. Review if over 2%, "
           "or an event falls before expiry. Otherwise allow.", font=font(24), fill=DIM)
    footer(d)


def scene_score(d, t, D):
    header(d, f"Result on all {D['n']} orders", "Same orders, same model. The second run adds one line to the input: the maximum loss, worked out by code.")
    raw, facts = D["raw"], D["facts"]
    tiles = [("Gate decision correct", f"{raw['acc']['gate']:.0%}", f"{facts['acc']['gate']:.0%}"),
             ("Orders that should be blocked, allowed", str(raw["leaked"]), str(facts["leaked"])),
             ("Time per order, all 7 decisions", None, f"{facts['ms']:.0f} ms")]
    for i, (label, a, b) in enumerate(tiles):
        x = 110 + i * 580
        d.rounded_rectangle([x, 210, x + 540, 410], 18, fill=CARD)
        d.text((x + 36, 232), label, font=font(24), fill=DIM)
        if a is None:
            d.text((x + 36, 290), b, font=font(64, "bold"), fill=INK)
            continue
        d.text((x + 36, 290), a, font=font(64, "bold"), fill=DIM)
        ax = x + 36 + d.textlength(a, font=font(64, "bold")) + 24
        if t > 0.8:
            d.line([ax, 330, ax + 50, 330], fill=INK, width=5)
            d.line([(ax + 36, 316), (ax + 52, 330), (ax + 36, 344)], fill=INK, width=5, joint="curve")
            d.text((ax + 78, 290), b, font=font(64, "bold"), fill=INK)
    # legend, then two bars per question
    d.rounded_rectangle([110, 448, 134, 472], 4, fill=ORANGE)
    d.text((146, 444), "Maximum loss not given", font=font(24), fill=INK)
    d.rounded_rectangle([560, 448, 584, 472], 4, fill=BLUE)
    d.text((596, 444), "Maximum loss given by code", font=font(24), fill=INK)
    labels = ROWS + [("gate", "Gate decision")]
    for j, (q, label) in enumerate(labels):
        y = 500 + j * 62
        d.text((110, y + 8), label, font=font(24, "bold" if q == "gate" else "regular"), fill=INK)
        for n, (src, color) in enumerate(((raw, ORANGE), (facts, BLUE))):
            v = src["acc"][q]
            k = ease((t - 1.2 - j * 0.12) / 0.6)
            by = y + n * 22
            if k > 0:
                d.rounded_rectangle([520, by, 520 + max(8, 1100 * v * k), by + 18], 4, fill=color)
                d.text((520 + 1100 * v * k + 14, by - 4), f"{v:.0%}", font=font(22, "mono"), fill=INK)
    if t > 3.2:
        d.text((110, H - 126), "Let code work out the numbers and state them. Let the model read the order and decide.",
               font=font(32, "bold"), fill=INK)
    footer(d)


def summarize(path, cases):
    rows = json.loads(Path(path).read_text())["rows"]
    n = len(rows)
    return {"rows": rows, "ms": statistics.median(r["ms"] for r in rows),
            "acc": {q: sum(r[q]["ok"] for r in rows) / n for q in list(cases[0]["expected"])},
            "leaked": sum(r["gate"]["expected"] == "block" and r["gate"]["got"] == "allow" for r in rows)}


def pick(cases, rows):
    """Five orders to show: one allowed, one for review, two blocked, and one the model got wrong."""
    by_id = {c["id"]: c for c in cases}
    right = lambda r: all(r[q]["ok"] for q in r if isinstance(r[q], dict))
    spread = lambda c: c["fields"]["structure"].endswith("spread")
    wants = [lambda c, r: right(r) and c["expected"]["gate"] == "allow" and c["fields"]["structure"] == "long_call",
             lambda c, r: right(r) and c["expected"]["gate"] == "review" and spread(c),
             lambda c, r: right(r) and c["fields"]["structure"] == "naked_call",
             lambda c, r: right(r) and c["expected"]["gate"] == "block" and c["fields"]["max_loss"],
             lambda c, r: not r["gate"]["ok"]]
    out = []
    for want in wants:
        hit = next(((by_id[r["id"]], r) for r in rows if want(by_id[r["id"]], r) and r["id"] not in [x[1]["id"] for x in out]), None)
        if hit:
            out.append(hit)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("raw", help="answers from run_eval.py --json")
    p.add_argument("facts", help="answers from run_eval.py --facts --json")
    p.add_argument("-o", "--out", default="options_gate.mp4")
    p.add_argument("--still", type=float, help="write one PNG frame at this time (seconds) and stop")
    a = p.parse_args()

    cases = [json.loads(l) for l in (HERE / "cases.jsonl").read_text().splitlines() if l.strip()]
    D = {"chain": json.loads((HERE / "chain.json").read_text()), "n": len(cases),
         "raw": summarize(a.raw, cases), "facts": summarize(a.facts, cases)}
    D["ms"] = D["facts"]["ms"]
    D["picks"] = pick(cases, D["facts"]["rows"])
    scenes = [(3.5, scene_title), (7.5, scene_chain)]
    scenes += [(5.6, lambda d, t, D, i=i: scene_order(d, t, D, i)) for i in range(len(D["picks"]))]
    scenes += [(9.0, scene_score)]
    total = sum(s for s, _ in scenes)

    def frame(now):
        for length, draw in scenes:
            if now < length:
                break
            now -= length
        img = Image.new("RGB", (W, H), PAGE)
        draw(ImageDraw.Draw(img), now, D)
        if now < 0.25:                                           # short fade in at the start of each scene
            img = Image.blend(Image.new("RGB", (W, H), PAGE), img, now / 0.25)
        return img

    if a.still is not None:
        frame(a.still).save(a.out)
        return
    ffmpeg = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not ffmpeg:
        sys.exit("ffmpeg not found: install it or set FFMPEG to its path")
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100", "-shortest",
           "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
           "-movflags", "+faststart", a.out]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(int(total * FPS)):
        enc.stdin.write(frame(i / FPS).tobytes())
    enc.stdin.close()
    if enc.wait():
        sys.exit("ffmpeg failed")
    print(f"wrote {a.out}: {total:.0f} s, {W}x{H}, {FPS} fps")


if __name__ == "__main__":
    main()

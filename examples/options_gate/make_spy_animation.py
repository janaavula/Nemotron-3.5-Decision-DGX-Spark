#!/usr/bin/env python3
"""Render a short animation of two SPY orders going through the gate: each order is typed in, drawn as a
profit-and-loss curve over SPY prices, placed on the event calendar, and then answered.

The first order, its context and the model's probabilities are the worked example in the README. The second
is order 90 in cases.jsonl, shown with the model's answers from facts.json (written by run_eval.py --facts
--json facts.json). Without that file it shows the expected answers from cases.jsonl instead.

  python3 make_spy_animation.py -o spy_gate.mp4
  python3 make_spy_animation.py --still 20 -o frame.png

Needs Pillow and ffmpeg.
"""
import argparse, math, os, shutil, subprocess, sys
from PIL import Image, ImageDraw, ImageFont

W, H, FPS, S = 1920, 1080, 30, 2
BG, CARD, LINE, TEXT, MUTED, TRACK = "#0b0f14", "#131a22", "#243040", "#e8eef4", "#8e9bab", "#1c2633"
BLUE, GREEN, AMBER, RED = "#6cb6ff", "#6fd08c", "#f5b942", "#f0616d"

CLOSE = 696.15
EVENTS = [(23, "Jan 8", "jobs report"), (28, "Jan 13", "CPI"), (42, "Jan 27", "Fed decision"),
          (51, "Feb 5", "jobs report"), (57, "Feb 11", "CPI")]
LAST_DAY = 57

# Scene 1 is the worked example in the README, with the model's own probabilities.
SPREAD = dict(
    tag="Example 1 of 2: a spread", length=19.5,
    order="BTO 3 SPY 01/29/27 730C / STO 3 SPY 01/29/27 735C, net debit 1.24",
    context="account $80,000, 0 SPY shares  \u00b7  max loss worked out by code: $372 (0.5%)",
    payoff=lambda p: (max(0.0, min(5.0, p - 730)) - 1.24) * 300, breakeven=731.24, vrange=(-600, 1300),
    legs=[(730, 4.9, "Buy 3 \u00d7 730 call", "ra", -10, 420), (735, 5.3, "Sell 3 \u00d7 735 call", "la", 10, 610)],
    loss_x=703, gain=("Max gain +$1,128", "ra", 1084, 374),
    exp_day=44, exp_label="Jan 29", cal_note=("3 events fall before expiration", AMBER),
    title="Seven decisions, one request", model=True,
    rows=[("What structure is it?", "debit_spread", 0.9977), ("Gains if SPY rises or falls?", "rises", 0.7186),
          ("Strike in or out of the money?", "otm", 0.9977), ("Event before expiration?", "yes", 0.9992),
          ("Unlimited loss?", "no", 0.8670), ("Over the 2% loss rule?", "within", 0.9988)],
    gate=[("BLOCK", 0.0010, RED), ("REVIEW", 0.9275, AMBER), ("ALLOW", 0.0715, GREEN)],
    verdict=("REVIEW", AMBER),
    reason="The loss is inside the 2% limit, but the jobs report, CPI and the Fed decision all land before "
           "expiration, so the order goes to review.")

# Scene 2 is order 90 in cases.jsonl. Its answers are the expected ones from that file, not model output.
BUY = dict(
    tag="Example 2 of 2: a simple buy", length=23.0,
    order="Buy 4 SPY Dec 31 2026 705 calls at 6.86.",
    context="account $170,000, 0 SPY shares  \u00b7  max loss worked out by code: $2,744 (1.6%)",
    payoff=lambda p: (max(0.0, p - 705) - 6.86) * 400, breakeven=711.86, vrange=(-5000, 17000),
    legs=[(705, 4.9, "Buy 4 \u00d7 705 call", "la", 10, 470)],
    loss_x=683, gain=("No cap on the gain as SPY rises", "ra", 965, 400),
    exp_day=15, exp_label="Dec 31", cal_note=("No events before expiration", GREEN),
    title="The same seven questions", model=False,
    rows=[("What structure is it?", "long_call", None), ("Gains if SPY rises or falls?", "rises", None),
          ("Strike in or out of the money?", "otm", None), ("Event before expiration?", "no", None),
          ("Unlimited loss?", "no", None), ("Over the 2% loss rule?", "within", None)],
    checks=["Max loss is 1.6% of the account, inside the 2% limit", "No calendar event on or before Dec 31"],
    verdict=("ALLOW", GREEN),
    reason="The most this buy can lose is the $2,744 paid, 1.6% of the account, and it expires before the first "
           "event on Jan 8, so the rules allow it.")
SCENES = [SPREAD, BUY]
TOTAL = sum(s["length"] for s in SCENES)

FONTS = {"regular": ["/System/Library/Fonts/Supplemental/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
         "bold": ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
         "mono": ["/System/Library/Fonts/Menlo.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]}
_fonts = {}
d = None


def font(size, kind="regular"):
    if (size, kind) not in _fonts:
        path = next(p for p in FONTS[kind] if os.path.exists(p))
        _fonts[size, kind] = ImageFont.truetype(path, int(size * S))
    return _fonts[size, kind]


def rgb(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def mix(c, a, base=CARD):
    a = max(0.0, min(1.0, a))
    return tuple(round(b + (f - b) * a) for f, b in zip(rgb(c), rgb(base)))


def ease(x):
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3


def T(x, y, s, size, kind="regular", fill=TEXT, anchor="la"):
    d.text((x * S, y * S), s, font=font(size, kind), fill=fill, anchor=anchor)


def R(x0, y0, x1, y1, r=0, fill=None, outline=None, width=1):
    d.rounded_rectangle([x0 * S, y0 * S, x1 * S, y1 * S], r * S, fill=fill, outline=outline, width=int(width * S))


def L(pts, fill, width=2):
    d.line([(x * S, y * S) for x, y in pts], fill=fill, width=int(width * S), joint="curve")


def dash(x, y0, y1, fill, width=2, step=10):
    y = y0
    while y < y1:
        L([(x, y), (x, min(y + step * 0.55, y1))], fill, width)
        y += step


def dot(x, y, r, fill):
    d.ellipse([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S], fill=fill)


def bar(x0, y, x1, h, frac, color):
    R(x0, y, x1, y + h, h / 2, fill=TRACK)
    w = (x1 - x0) * frac
    if w >= h:
        R(x0, y, x0 + w, y + h, h / 2, fill=color)
    elif frac > 0:
        dot(x0 + h / 2, y + h / 2, h / 2, color)


def money(v):
    return ("+" if v > 0 else "−" if v < 0 else "") + f"${abs(v):,.0f}"


# ---------- chart geometry ----------
CX0, CX1, CY0, CY1 = 150, 1090, 335, 690
P0, P1 = 680, 750


def px(p):
    return CX0 + (p - P0) / (P1 - P0) * (CX1 - CX0)


def tick(x, y, color):
    L([(x, y + 9), (x + 7, y + 16), (x + 20, y + 1)], color, 4)


def left_panel(t, sc):
    payoff, be = sc["payoff"], sc["breakeven"]
    v0, v1 = sc["vrange"]
    max_loss = payoff(P0)

    def py(v):
        return CY1 - (v - v0) / (v1 - v0) * (CY1 - CY0)

    R(70, 170, 1130, 960, 18, fill=CARD, outline=LINE)

    # order, typed in
    order = sc["order"]
    R(100, 192, 1100, 252, 10, fill="#0b1118", outline=LINE)
    R(100, 192, 105, 252, 2, fill=BLUE)
    n = int(len(order) * max(0.0, min(1.0, (t - 0.5) / 2.3)))
    T(124, 222, order[:n], 23, "mono", TEXT, "lm")
    if n < len(order) and int(t * 3) % 2 == 0:
        x = 124 + d.textlength(order[:n], font=font(23, "mono")) / S
        R(x + 2, 208, x + 5, 236, 0, fill=BLUE)
    a = ease((t - 2.9) / 0.6)
    T(100, 264, f"SPY closed at {CLOSE:.2f}  \u00b7  " + sc["context"], 18, fill=mix(MUTED, a))

    # payoff chart
    a = ease((t - 3.0) / 0.6)
    T(100, 302, "Profit or loss at expiration, by SPY price", 20, "bold", mix(TEXT, a))
    for p in range(P0, P1 + 1, 10):
        L([(px(p), CY1), (px(p), CY1 + 6)], mix(LINE, a), 1.5)
        T(px(p), CY1 + 10, str(p), 16, fill=mix(MUTED, a), anchor="ma")
    L([(CX0, py(0)), (CX1, py(0))], mix(LINE, a), 1.5)
    T(CX0 - 10, py(0), "$0", 16, fill=mix(MUTED, a), anchor="rm")

    a = ease((t - 3.3) / 0.6)                                    # where SPY is now
    if a > 0:
        dash(px(CLOSE), CY0 + 28, CY1, mix(BLUE, a), 2)
        T(px(CLOSE), CY0 + 6, f"SPY now {CLOSE:.2f}", 17, "bold", mix(BLUE, a), "ma")

    g = ease((t - 4.2) / 2.2)                                    # the curve draws left to right
    if g > 0:
        lim = P0 + (P1 - P0) * g
        ps = [P0 + i * 0.25 for i in range(int((lim - P0) / 0.25) + 1)] + [lim]
        loss = [p for p in ps if p <= be] + ([be] if lim > be else [])
        gain = ([be] if lim > be else []) + [p for p in ps if p > be]
        for seg, c in ((loss, RED), (gain, GREEN)):
            if len(seg) > 1:
                poly = [(px(seg[0]), py(0))] + [(px(p), py(payoff(p))) for p in seg] + [(px(seg[-1]), py(0))]
                d.polygon([(x * S, y * S) for x, y in poly], fill=mix(c, 0.16))
                L([(px(p), py(payoff(p))) for p in seg], c, 4)
    for k, when, label, anchor, dx, ly in sc["legs"]:
        a = ease((t - when) / 0.5)
        if a > 0:
            dash(px(k), CY0 + 28, CY1, mix(TEXT, a * 0.55), 1.5)
            T(px(k) + dx, ly, label, 18, "bold", mix(TEXT, a), anchor)
    a = ease((t - 6.2) / 0.5)
    if a > 0:
        T(px(sc["loss_x"]), py(max_loss) + 10, f"Max loss {money(max_loss)}", 18, "bold", mix(RED, a))
        label, anchor, gx, gy = sc["gain"]
        T(gx, gy, label, 18, "bold", mix(GREEN, a), anchor)

    if t > 6.6:                                                  # SPY sweeps across possible expiration prices
        p = 715 - 30 * math.cos((t - 6.6) * 0.75)
        v = payoff(p)
        c = GREEN if v > 0 else RED
        dash(px(p), min(py(v), py(0)), max(py(v), py(0)), mix(c, 0.6), 1.5, 8)
        dot(px(p), py(v), 9, CARD)
        dot(px(p), py(v), 7, c)
        T(1100, 302, money(v), 20, "bold", c, "ra")
        w = d.textlength(money(v), font=font(20, "bold")) / S
        T(1100 - w - 10, 302, f"If SPY expires at {p:.2f}:", 20, fill=MUTED, anchor="ra")

    # calendar
    a = ease((t - 7.6) / 0.6)
    T(100, 742, "Calendar between today and expiration", 20, "bold", mix(TEXT, a))
    ty, exp = 848, sc["exp_day"]

    def tx(day):
        return CX0 + day / LAST_DAY * (CX1 - CX0)

    L([(tx(0), ty), (tx(LAST_DAY), ty)], mix(LINE, a), 3)
    life = ease((t - 8.0) / 1.6)
    if life > 0:
        L([(tx(0), ty), (tx(exp * life), ty)], BLUE, 5)
    if a > 0:
        dot(tx(0), ty, 7, mix(BLUE, a))
        T(tx(0), ty + 16, "Dec 16", 17, "bold", mix(TEXT, a), "ma")
        T(tx(0), ty + 38, "today", 16, fill=mix(MUTED, a), anchor="ma")
    for i, (day, date, name) in enumerate(EVENTS):
        before = day <= exp
        e = ease((t - (8.3 + i * 0.35)) / 0.45)
        if e > 0:
            c = AMBER if before else MUTED
            dot(tx(day), ty, 4 + 5 * e, mix(c, e if before else e * 0.6))
            T(tx(day), ty - 58, date, 17, "bold", mix(TEXT if before else MUTED, e), "ma")
            T(tx(day), ty - 36, name, 16, fill=mix(c, e), anchor="ma")
    e = ease((t - 9.7) / 0.5)
    if e > 0:
        R(tx(exp) - 3, ty - 16, tx(exp) + 3, ty + 16, 2, fill=mix(BLUE, e))
        T(tx(exp), ty + 22, sc["exp_label"], 17, "bold", mix(BLUE, e), "ma")
        T(tx(exp), ty + 44, "order expires", 16, fill=mix(BLUE, e), anchor="ma")
        T(1100, 742, sc["cal_note"][0], 20, "bold", mix(sc["cal_note"][1], e), "ra")


def right_panel(t, sc):
    X0, X1 = 1170, 1850
    R(X0, 170, X1, 960, 18, fill=CARD, outline=LINE)
    T(X0 + 30, 196, sc["title"], 28, "bold")
    first, step = 10.9, 0.55
    gate_at = first + len(sc["rows"]) * step + 0.2
    if not sc["model"]:
        status, c = "correct answers from the test set, not model output", MUTED
    elif t < 10.2:
        status, c = "waiting for the order", MUTED
    elif t < gate_at + 1.2:
        status, c = "model is reading the order" + "." * (1 + int(t * 3) % 3), BLUE
    else:
        status, c = f"answered in about {sc.get('ms', 270):.0f} ms", GREEN
    T(X0 + 30, 236, status, 19, fill=c)

    for i, (q, ans, conf) in enumerate(sc["rows"]):
        y = 285 + i * 61
        e = ease((t - (first + i * step)) / 0.5)
        T(X0 + 30, y + 16, q, 19, fill=mix(TEXT, 0.45 + 0.55 * e), anchor="lm")
        R(X0 + 318, y, X0 + 468, y + 32, 6, fill=TRACK, outline=LINE)
        if e > 0:
            T(X0 + 393, y + 16, ans, 16, "mono", mix(TEXT, e, TRACK), "mm")
        if conf is not None:
            bar(X0 + 484, y + 11, X0 + 590, 10, conf * e, BLUE)
            if e > 0:
                T(X1 - 28, y + 16, f"{conf * e * 100:.1f}%", 17, fill=mix(TEXT, e), anchor="rm")
        L([(X0 + 30, y + 46), (X1 - 28, y + 46)], LINE, 1)

    T(X0 + 30, 662, "Gate: allow, review or block?", 22, "bold")
    if sc["model"]:
        for i, (name, p, c) in enumerate(sc["gate"]):
            y = 708 + i * 44
            e = ease((t - (gate_at + i * 0.15)) / 0.8)
            T(X0 + 30, y + 8, name, 18, "bold", mix(c, 0.5 + 0.5 * e), "lm")
            bar(X0 + 140, y + 2, X0 + 560, 12, p * e, c)
            if e > 0:
                T(X1 - 28, y + 8, f"{p * e * 100:.1f}%", 18, "bold", mix(c, e), "rm")
    else:
        for i, (name, c) in enumerate((("BLOCK", RED), ("REVIEW", AMBER), ("ALLOW", GREEN))):
            x = X0 + 30 + i * 210                                # the three outcomes, shown from the start
            e = ease((t - gate_at) / 0.5) if name == sc["verdict"][0] else 0
            R(x, 700, x + 196, 738, 8, fill=mix(c, 0.22 * e), outline=mix(c, 0.35 + 0.65 * e), width=1 + e)
            T(x + 98, 719, name, 18, "bold", mix(c, 0.45 + 0.55 * e), "mm")
        for i, line in enumerate(sc["checks"]):
            y = 758 + i * 40
            e = ease((t - (gate_at + 0.3 + i * 0.4)) / 0.5)
            if e > 0:
                tick(X0 + 32, y, mix(GREEN, e))
                T(X0 + 70, y + 9, line, 19, fill=mix(TEXT, e), anchor="lm")

    name, color = sc["verdict"]
    e = ease((t - (gate_at + 1.3)) / 0.45)                       # the verdict
    if e > 0:
        cx, cy, hw, hh = (X0 + X1) / 2, 893, 200 * (0.8 + 0.2 * e), 36 * (0.8 + 0.2 * e)
        R(cx - hw, cy - hh, cx + hw, cy + hh, 12, fill=mix(color, e))
        T(cx, cy, name, 40, "bold", mix("#0b0f14", e, CARD), "mm")
    return gate_at + 1.3


def frame(now):
    global d
    t, sc = now, SCENES[-1]
    for s in SCENES:
        if t < s["length"]:
            sc = s
            break
        t -= s["length"]
    else:
        t += SCENES[-1]["length"]
    img = Image.new("RGB", (W * S, H * S), BG)
    d = ImageDraw.Draw(img)
    T(70, 52, "A decision model gates a SPY option order", 46, "bold")
    T(1850, 78, sc["tag"], 24, "bold", BLUE, "rm")
    T(70, 116, "NVIDIA Nemotron 3.5 Decision 8B on one DGX Spark. It writes no text: it returns a probability "
      "for each allowed answer.", 23, fill=MUTED)
    left_panel(t, sc)
    verdict_at = right_panel(t, sc)
    a = ease((t - verdict_at - 0.7) / 0.6)
    T(70, 982, sc["reason"], 22, fill=mix(TEXT, a, BG))
    a = ease((t - verdict_at - 1.8) / 0.6) if sc is SCENES[-1] else 0
    T(70, 1022, "On 210 test orders the gate was right 94% of the time with the max loss stated by code, 69% without it."
      "  Software demo, not investment advice.", 19, fill=mix(MUTED, a, BG))
    img = img.reduce(S)
    if t < 0.3:
        img = Image.blend(Image.new("RGB", (W, H), BG), img, t / 0.3)
    return img


def use_model_answers(path, case_id=90):
    """Fill the buy scene with the model's own answers for that order, from a file written by run_eval.py --json."""
    import json
    row = next(r for r in json.load(open(path))["rows"] if r["id"] == case_id)
    keys = ("structure", "direction", "moneyness", "event", "unlimited", "size")
    BUY["rows"] = [(q, row[k]["got"], row[k]["confidence"]) for (q, _, _), k in zip(BUY["rows"], keys)]
    probs, got = row["gate"]["probabilities"], row["gate"]["got"]
    colors = {"block": RED, "review": AMBER, "allow": GREEN}
    BUY["gate"] = [(k.upper(), probs[k], colors[k]) for k in ("block", "review", "allow")]
    BUY["verdict"] = (got.upper(), colors[got])
    BUY["model"], BUY["ms"] = True, row["ms"]
    if got != "allow":
        BUY["reason"] = ("The rules call for allow here: the loss is 1.6% of the account and no event falls before "
                         f"expiration. The model answered {got}.")
    wrong = [k for k in keys + ("gate",) if not row[k]["ok"]]
    print(f"order {case_id}: gate {got} at {row['gate']['confidence']:.4f}, wrong answers: {wrong or 'none'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="spy_gate.mp4")
    ap.add_argument("--still", type=float)
    ap.add_argument("--facts", help="answers file from run_eval.py --facts --json, to show the model's answers on the buy order")
    a = ap.parse_args()
    default = os.path.join(os.path.dirname(os.path.abspath(__file__)), "facts.json")
    facts = a.facts or (default if os.path.exists(default) else None)
    if facts:
        use_model_answers(facts)
    if a.still is not None:
        frame(a.still).save(a.out)
        return
    ffmpeg = os.environ.get("FFMPEG") or shutil.which("ffmpeg") or sys.exit("ffmpeg not found")
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100", "-shortest",
           "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
           "-movflags", "+faststart", a.out]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(int(TOTAL * FPS)):
        enc.stdin.write(frame(i / FPS).tobytes())
    enc.stdin.close()
    if enc.wait():
        sys.exit("ffmpeg failed")
    print(f"wrote {a.out}: {TOTAL:.0f} s, {W}x{H}, {FPS} fps")


if __name__ == "__main__":
    main()

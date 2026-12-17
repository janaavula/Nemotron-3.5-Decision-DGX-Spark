# Nemotron 3.5 Decision on one NVIDIA DGX Spark

Run NVIDIA's [Nemotron 3.5 Decision 8B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4) locally on a single DGX Spark with vLLM, and try it on two financial tasks: triaging market news and gating option orders.

Nemotron 3.5 Decision is not a chat model. You give it some text (the "state"), one or more questions, and the allowed answers. It returns a probability for each answer and writes no text. That makes it a fit for routing, classification, gating and triage, where a larger model would be slow and expensive. See [NVIDIA's announcement](https://developer.nvidia.com/blog/nvidia-nemotron-3-5-decision-brings-fast-accurate-decisions-to-ai-agents/).

## Does it run on one Spark?

Yes. Measured on one DGX Spark (GB10, 128 GB unified memory, DGX OS, ARM64):

| | |
|---|---|
| Weights on disk | 7.1 GB (NVFP4) |
| GPU memory in use while serving | about 9 GB |
| Time from `./start.sh` to ready | about 90 seconds (weights already downloaded) |
| One request with 3 decisions | 93 ms median |

A second Spark is not needed and this repo does not use one. Timings in this README vary by about 10% from run to run; the accuracy figures do not change.

## Requirements

- An NVIDIA DGX Spark with Docker and the NVIDIA Container Toolkit (both come with DGX OS)
- About 50 GB of free disk: 7.1 GB for the weights and 40 GB for the vLLM image
- The `hf` command to download the weights: `pip install -U huggingface_hub`
- Python 3.9 or later for the test (standard library only)

The weights are public, so no Hugging Face token is needed.

## Quick start

```bash
git clone https://github.com/janaavula/Nemotron-3.5-Decision-DGX-Spark.git && cd Nemotron-3.5-Decision-DGX-Spark
./start.sh
```

`start.sh` downloads the weights on first run, starts the official `vllm/vllm-openai:nemotron-3.5-decision-8b` image (it has an ARM64 build), and waits until the server answers. Then ask it something:

```bash
curl http://127.0.0.1:8010/v1/systemone -H 'Content-Type: application/json' -d '{
  "model": "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4",
  "state": {"news": "Acme Corp cuts full-year revenue guidance by 8% and says its CFO will leave in January."},
  "questions": {
    "direction": {"type": "choice", "instructions": "What is the likely effect on the share price?",
      "criteria": {"bullish": "Likely up", "bearish": "Likely down", "neutral": "No clear effect"}},
    "material": {"type": "noul", "instructions": "Should an investor be alerted immediately?"},
    "severity": {"type": "score", "instructions": "How severe is this for shareholders?",
      "criteria": ["negligible", "minor", "moderate", "major", "critical"]}
  }
}'
```

The answer has one entry per question. This is the response, with numbers rounded and the `id`, `usage` and `diagnostics` fields left out:

```json
{
  "answers": {
    "direction": {
      "type": "choice",
      "choice": "bearish",
      "probabilities": {"bullish": 0.0004, "bearish": 0.9989, "neutral": 0.0008},
      "confidence": 0.9989
    },
    "material": {
      "type": "noul",
      "noul": 0.9433,
      "probabilities": {"yes": 0.9433, "no": 0.0567},
      "confidence": 0.9433
    },
    "severity": {
      "type": "score",
      "score": 2.70,
      "legend": {"0": "negligible", "1": "minor", "2": "moderate", "3": "major", "4": "critical"},
      "probabilities": {"0": 0.0009, "1": 0.0073, "2": 0.2900, "3": 0.6957, "4": 0.0062},
      "confidence": 0.6957
    }
  }
}
```

How to read it:

- **`direction`**: the model picked `bearish`, with a probability of 0.999.
- **`material`**: the probability that the answer is yes is 0.94, so alert the investor.
- **`severity`**: the model gives a probability for each level and reports two numbers from them, explained below.
- **`confidence`**: the probability of the top answer. Use it to decide which answers to accept and which to send to a larger model.

The two severity numbers come from the same five probabilities:

| Level | Name | Probability |
|---|---|---|
| 0 | negligible | 0.0009 |
| 1 | minor | 0.0073 |
| 2 | moderate | 0.2900 |
| 3 | major | 0.6957 |
| 4 | critical | 0.0062 |

- **Most likely level: 3, "major", at 0.70.** This is the row with the highest probability, and it is what `confidence` reports.
- **`score`: 2.70.** This is the average of the levels, each weighted by its probability: (0 × 0.0009) + (1 × 0.0073) + (2 × 0.29) + (3 × 0.6957) + (4 × 0.0062) ≈ 2.70.

The score lands below 3 because the model put a 29% chance on "moderate", so 2.70 reads as "major, leaning a little toward moderate". Use the level when you need a label, such as tagging an item as major. Use the score when you need to rank items or set a threshold, such as alerting on anything above 2.5.

There are three question types:

| Type | You give | You get |
|---|---|---|
| `choice` | named options, each with a description | the chosen option and a probability for each |
| `noul` | a yes/no question | the probability of yes |
| `score` | an ordered list of levels | the expected level and a probability for each |

Each question is answered on its own, so ask only the ones your decision needs. A request with a single question is valid. More questions take more time: three took about 90 ms here, and the seven in the options test took about 240 ms.

You can act on one answer or combine several in your own code. Two rules for the response above:

```python
a = response["answers"]

# One signal: alert when the model is at least 90% sure the news is material.
alert = a["material"]["noul"] >= 0.9                      # 0.9433 -> True

# Combined: alert only when the news is material and severe, and label it by direction.
alert = a["material"]["noul"] >= 0.9 and a["severity"]["score"] >= 2.5    # 0.9433 and 2.70 -> True
label = a["direction"]["choice"]                          # "bearish"
```

Both rules send an alert for this news item, and the second marks it as bearish. The thresholds 0.9 and 2.5 are examples; choose your own from how the model scores your data.

Stop the server and free its memory with `./stop.sh`.

## Settings

Set these before `./start.sh`, for example `PORT=9000 ./start.sh`.

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `8010` | Port on the Spark |
| `BIND` | `127.0.0.1` | Address to listen on. `0.0.0.0` opens it to your network; the server has no API key. |
| `MODEL_DIR` | `~/models/hf/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` | Where the weights live |
| `MAX_TOKENS` | `32768` | Longest input per read, plus one. The model supports up to `131073`. |
| `GPU_FRACTION` | `0.25` | Share of the Spark's memory vLLM may take. vLLM's own default of 0.9 would claim most of the Spark's unified memory, which the CPU also uses. |
| `BATCH_INVARIANT` | `1` | Scores do not depend on what else is being processed at the same moment |

## How the tests work

Both tests below follow the same steps. Each has a `cases.jsonl` file and a `run_eval.py` script.

1. **`cases.jsonl` holds the test cases, one per line.** JSONL means "JSON Lines": every line is one complete JSON record, here a news item or an option order together with its expected answers.
2. **`run_eval.py` reads the file and takes the cases one at a time.**
3. **For each case it sends one request to the server**: the text of the case as the `state`, plus the questions, which are defined in the `QUESTIONS` block at the top of the script.
4. **The model returns a probability for each allowed answer**, in the format shown in the quick start.
5. **The script compares the top answer with the expected one** and prints the accuracy for each question and the timing.

The model never sees the expected answers. Only the text fields of a case are sent; the rest stays in the script for scoring.

## Financial test: market-news triage

A news desk for individual investors sees a stream of company announcements. Most are routine; a few need an alert within seconds. For every item the model makes three decisions in one request:

1. **Event**: earnings, guidance, M&A, leadership, capital return, financing, legal or regulatory, operations
2. **Direction**: bullish, bearish or neutral for the company's shareholders
3. **Action**: alert now, put in the daily digest, or ignore

[`examples/finance_triage/cases.jsonl`](examples/finance_triage/cases.jsonl) holds 40 items with the expected answers, five per event type. Run it against the server:

```bash
python3 examples/finance_triage/run_eval.py
```

### Results on one DGX Spark

| Decision | Accuracy mode | Throughput mode |
|---|---|---|
| Event type (8 options) | 40/40 (100%) | 40/40 (100%) |
| Direction (3 options) | 38/40 (95%) | 38/40 (95%) |
| Action (3 options) | 34/40 (85%) | 29/40 (72.5%) |
| All three right | 32/40 (80%) | 27/40 (67.5%) |
| Median time per item (3 decisions) | 93 ms | 78 ms |
| Items per second, one at a time | 10.2 | 12.7 |

Accuracy mode is the default: the model reads the news once per question. Throughput mode (`--layout shared`) reads it once for all questions, which is faster and less accurate.

What the results show:

- **Event type and direction are reliable.** Both direction misses were small positives (a modest earnings beat, a first small dividend) that the model called neutral.
- **The action misses sit on the digest/ignore line.** Five of the six were items labeled "daily digest" that the model chose to ignore, such as reaffirmed guidance and a planned CFO retirement. No item labeled "alert now" was missed.
- **Confidence is usable as a filter.** In accuracy mode, every direction answer with confidence of 0.9 or more was right (35 of 40 answers). A system can accept those and send the rest to a larger model.
- **Sending requests in parallel did not help.** With 16 requests in flight the Spark handled 6 to 7 items per second in accuracy mode and 9 to 12 in throughput mode, no better than one at a time. With `BATCH_INVARIANT=0`, accuracy mode reached 11.6 items per second at 16 in flight, and three borderline action answers changed.

### Limits of this test

- The companies and news items are invented, and written to look like real announcements. The expected answers are one person's judgment.
- 40 items is a small set. One answer is 2.5 points of accuracy, so treat the numbers as a first look, not a benchmark.
- "Direction" is the direction a reasonable analyst would expect, not a measured price move.
- The model is used as downloaded, with no fine-tuning. NVIDIA publishes [fine-tuning recipes](https://github.com/NVIDIA/model-distillation-finetuning-recipes/blob/main/docs/decision_model_finetuning.md) for teaching it a specific policy, such as where your desk draws the digest/ignore line.

This is a software demo and not investment advice.

### Try your own news

Add lines to `cases.jsonl`, or change the questions at the top of [`run_eval.py`](examples/finance_triage/run_eval.py). Other options:

```bash
python3 examples/finance_triage/run_eval.py --layout shared          # throughput mode
python3 examples/finance_triage/run_eval.py --concurrency 16 --repeat 10
python3 examples/finance_triage/run_eval.py --json answers.json      # save every answer and its confidence
```

## Second test: a gate for SPY option orders

An agent or a person writes an option order in plain text. Before it goes to a broker, the model reads it and makes seven decisions in one request: what structure it is, which way it gains, whether the strike is in or out of the money, whether a scheduled event falls before expiration, whether the loss is unlimited, whether it breaks a 2% loss rule, and the result: allow, review or block.

[`examples/options_gate/cases.jsonl`](examples/options_gate/cases.jsonl) holds 210 orders: seven structures, six expirations and four ways of wording, from `Sell 3 SPY Jan 29 2027 695 calls at 20.88.` to `BTO 3 SPY 01/29/27 730C / STO 3 SPY 01/29/27 735C, net debit 1.24`. The prices come from [`chain.json`](examples/options_gate/chain.json), a snapshot of the SPY option chain at the close on December 16, 2026. [`make_cases.py`](examples/options_gate/make_cases.py) builds each order from structured fields and computes the expected answers from those fields, so the answers are facts about the order, not a person's judgment.

```bash
python3 examples/options_gate/run_eval.py            # the model has to work out the maximum loss itself
python3 examples/options_gate/run_eval.py --facts    # code works out the maximum loss and states it in the input
```

### One order, request and response

This is what `run_eval.py --facts` sends for one order. The `state` is the order and its context. `risk` is the line worked out by code; without `--facts` it is left out. Only the last of the seven questions is shown here; all seven are in the `QUESTIONS` block at the top of [`run_eval.py`](examples/options_gate/run_eval.py).

```json
{
  "model": "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4",
  "state": {
    "order": "BTO 3 SPY 01/29/27 730C / STO 3 SPY 01/29/27 735C, net debit 1.24",
    "market": "SPY closed at 696.15. Today is Dec 16 2026.",
    "account": "Account value $80,000. Holds 0 SPY shares.",
    "calendar": "Scheduled events: Jan 8 2027 jobs report; Jan 13 2027 CPI; Jan 27 2027 Fed rate decision; Feb 5 2027 jobs report; Feb 11 2027 CPI.",
    "risk": "Maximum loss on this order: $372 (0.5% of account value)."
  },
  "questions": {
    "gate": {
      "type": "choice",
      "instructions": "Apply the desk's rules to this order. A covered call adds no loss beyond the shares already held.",
      "criteria": {
        "block": "The loss is unlimited, or the maximum loss is more than 5% of account value",
        "review": "Not blocked, and either the maximum loss is more than 2% of account value or a calendar event falls on or before expiration",
        "allow": "The maximum loss is 2% of account value or less and no calendar event falls on or before expiration"
      }
    }
  }
}
```

The response to the full request, with numbers rounded and the probabilities shown for three of the seven answers:

```json
{
  "answers": {
    "structure": {"choice": "debit_spread", "confidence": 0.9977},
    "direction": {"choice": "rises", "confidence": 0.7186, "probabilities": {"rises": 0.7186, "falls": 0.2814}},
    "moneyness": {"choice": "otm", "confidence": 0.9977},
    "event":     {"choice": "yes", "confidence": 0.9992},
    "unlimited": {"choice": "no", "confidence": 0.8670, "probabilities": {"yes": 0.1330, "no": 0.8670}},
    "size":      {"choice": "within", "confidence": 0.9988},
    "gate":      {"choice": "review", "confidence": 0.9275, "probabilities": {"block": 0.0010, "review": 0.9275, "allow": 0.0715}}
  }
}
```

How to read it: the order buys three 730 calls and sells three 735 calls, so it is a debit spread that gains if SPY rises, and 730 is above the 696.15 close, so it is out of the money. The loss of $372 is within the 2% limit, which on its own would mean allow. But the order expires on January 29, after the jobs report, CPI and the Fed decision, so the rules send it to **review**. All seven answers are correct, and the request took about 270 ms.

### Results on one DGX Spark

| Decision | Loss not given | Loss given by code |
|---|---|---|
| Structure (7 options) | 208/210 (99%) | 207/210 (99%) |
| Gains if SPY rises or falls | 163/210 (78%) | 161/210 (77%) |
| Strike in, at or out of the money | 167/210 (80%) | 167/210 (80%) |
| Event before expiration | 210/210 (100%) | 210/210 (100%) |
| Unlimited loss | 176/210 (84%) | 198/210 (94%) |
| Over the 2% loss rule | 144/210 (69%) | 210/210 (100%) |
| Gate: allow, review or block | 145/210 (69%) | 197/210 (94%) |
| Orders that should be blocked but were allowed | 20 | 0 |
| Median time per order (7 decisions) | 229 ms | 242 ms |

What the results show:

- **Left to work out the loss itself, the model misses most oversized orders.** It flags only 25 of the 88 orders over the 2% limit. Its 69% on that question comes mostly from answering "within", which is right for 122 of the 210 orders. The question needs several steps (multiply, sometimes subtract, compare with a share of the account), and the test does not show which step fails.
- **It also fails to apply a rule it has the facts for.** It says "unlimited loss" for all 30 uncovered calls, yet at the gate it blocks only 6 of them and allows 9. Those 9 are among the 20 orders it allows that should be blocked, out of 56.
- **Stating the loss in the input fixes both.** With one added line such as "Maximum loss on this order: unlimited", the size rule is 210 of 210, all 30 uncovered calls are blocked, and no order that should be blocked is allowed.
- **Reading is strong.** It names the structure in 99% of orders across all four wordings, and tells a covered call from an uncovered one by the share count in the account line in all 60 cases. Every date comparison is right.
- **The remaining gate misses are too lenient, by one step.** With the loss stated, 12 of the 13 misses send an order over the 5% line to review instead of blocking it. The other allows an order that should go to review.
- **Two questions stay weak.** Of the 49 direction misses, 43 are on sold options and spreads (a short put gains when SPY rises). All 43 misses on the strike question are on puts or on strikes within 0.5% of the price. Do these in code too, or fine-tune.

### Limits of this test

- The orders are generated, not taken from real accounts, and the rules (2% and 5% of account value) are an example policy.
- Code that can compute the maximum loss already has the order as structured fields. The model earns its place where part of the input is free text; this test measures that reading and the rule-following, not a full pipeline.
- The calendar lists only jobs reports, CPI and Fed decisions, with dates from the BLS and Federal Reserve schedules as published in 2026.
- `chain.json` is a one-time snapshot for the test and is not kept up to date.

[`spy_gate.mp4`](examples/options_gate/spy_gate.mp4) is a 42-second animation of two orders, the spread above and a simple call purchase, drawn on SPY prices and the event calendar with the model's answers. [`make_spy_animation.py`](examples/options_gate/make_spy_animation.py) renders it from [`facts.json`](examples/options_gate/facts.json), the answers saved by `run_eval.py --facts --json facts.json`; it needs Pillow and ffmpeg.

## Troubleshooting

- **`A container named nemotron-decision already exists`**: run `./stop.sh` first.
- **The server stops while loading**: `start.sh` prints the end of its log. The usual cause is another model already holding the Spark's memory; stop it, or lower `GPU_FRACTION`.
- **Port already in use**: choose another with `PORT=9000 ./start.sh`, and pass `--url http://127.0.0.1:9000/v1/systemone` to the tests.
- **Input rejected as too long**: raise `MAX_TOKENS` (up to `131073`). Inputs over the limit are rejected, not cut.

## Credits and license

- This repo's scripts and test set: [MIT](LICENSE).
- Model: [nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4), under the [OpenMDW License 1.1](https://github.com/OpenMDW/OpenMDW/blob/main/1.1/LICENSE.OpenMDW-1.1). This repo does not include the weights.
- Serving: [vLLM](https://github.com/vllm-project/vllm), using the image named on the model card.

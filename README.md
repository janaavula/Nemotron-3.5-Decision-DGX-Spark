# Nemotron 3.5 Decision on one NVIDIA DGX Spark

Run NVIDIA's [Nemotron 3.5 Decision 8B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4) locally on a single DGX Spark with vLLM, and try it on a financial task: triaging market news.

Nemotron 3.5 Decision is not a chat model. You give it some text (the "state"), one or more questions, and the allowed answers. It returns a probability for each answer and writes no text. That makes it a fit for routing, classification, gating and triage, where a larger model would be slow and expensive. See [NVIDIA's announcement](https://developer.nvidia.com/blog/nvidia-nemotron-3-5-decision-brings-fast-accurate-decisions-to-ai-agents/).

## Does it run on one Spark?

Yes. Measured on one DGX Spark (GB10, 128 GB unified memory, DGX OS, ARM64):

| | |
|---|---|
| Weights on disk | 7.1 GB (NVFP4) |
| GPU memory in use while serving | about 10 GB |
| Time from `./start.sh` to ready | about 90 seconds (weights already downloaded) |
| One request with 3 decisions | 93 ms median |

A second Spark is not needed and this repo does not use one.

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

The answer has one entry per question: `bearish` at 0.999, `material` at 0.99, and a severity of 2.8 on the 0 to 4 scale ("major" is the most likely level).

There are three question types:

| Type | You give | You get |
|---|---|---|
| `choice` | named options, each with a description | the chosen option and a probability for each |
| `noul` | a yes/no question | the probability of yes |
| `score` | an ordered list of levels | the expected level and a probability for each |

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
- **Sending requests in parallel did not help.** With 16 requests in flight the Spark handled 6.5 items per second in accuracy mode and 11.8 in throughput mode, no better than one at a time. With `BATCH_INVARIANT=0`, accuracy mode reached 11.6 items per second at 16 in flight, and three borderline action answers changed.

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

## Troubleshooting

- **`A container named nemotron-decision already exists`**: run `./stop.sh` first.
- **The server stops while loading**: `start.sh` prints the end of its log. The usual cause is another model already holding the Spark's memory; stop it, or lower `GPU_FRACTION`.
- **Port already in use**: choose another with `PORT=9000 ./start.sh`, and pass `--url http://127.0.0.1:9000/v1/systemone` to the test.
- **Input rejected as too long**: raise `MAX_TOKENS` (up to `131073`). Inputs over the limit are rejected, not cut.

## Credits and license

- This repo's scripts and test set: [MIT](LICENSE).
- Model: [nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4), under the [OpenMDW License 1.1](https://github.com/OpenMDW/OpenMDW/blob/main/1.1/LICENSE.OpenMDW-1.1). This repo does not include the weights.
- Serving: [vLLM](https://github.com/vllm-project/vllm), using the image named on the model card.

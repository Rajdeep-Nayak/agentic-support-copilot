# Triage router: a fine-tuned small model served with vLLM

Every customer message is triaged before the agent runs: intent, priority, sentiment, and whether
a human must take over. That is a narrow classification task, so a general 120B model is overkill
for it. This folder fine-tunes **Qwen3-0.6B** to do it and serves the result with **vLLM**.

| | Main LLM triage | Router |
|---|---|---|
| Model | gpt-oss-120b (hosted) or Claude | Qwen3-0.6B + LoRA, merged |
| Serving | provider API | vLLM, OpenAI-compatible, JSON-schema constrained |
| Cost per 1K messages | provider pricing | self-hosted GPU time only |

Scores for both come from `python -m evals.run triage` (see results below once run).

## How it works

- **Data** (`build_train_data.py`): 3,200 messages assembled from request templates, sentiment
  and escalation phrases, and typos and a few Hinglish filler words (the messages are otherwise English). Labels follow from those pieces through the
  same rubric as the triage prompt, so they are correct by construction and fully reproducible.
- **Test set** (`evals/datasets/triage_test.jsonl`): 82 messages written by hand with different
  wording, never used for training. `evals/check_datasets.py` fails CI if any test message
  appears in the training data.
- **Training** (`train.py`): LoRA (r=16, all linear layers) with TRL's SFTTrainer, loss on the
  label JSON only. The prompt is built with the model's chat template exactly as vLLM builds it at
  inference (thinking disabled), so there is no train/serve skew. The adapter is merged into the
  base weights for serving.
- **Serving**: `vllm serve <merged model> --served-model-name novamart-router`. The app sends a
  JSON schema with each request (`response_format`), so vLLM's structured outputs guarantee a
  valid `Triage` object.
- **Wiring**: set `ROUTER_BASE_URL` and triage goes to the router; leave it unset and the main LLM
  triages as before. Nothing else in the agent changes.

## Run it

**Free GPU (recommended):** open `train_router_colab.ipynb` in Colab with a T4 runtime and run all
cells. It trains, serves with vLLM, and runs the triage eval (about 30 to 40 minutes).

**Your own GPU:**

```bash
pip install -e ".[train]"
python -m router.build_train_data
python -m router.train --out router-out --push your-username/novamart-router
ROUTER_MODEL_ID=your-username/novamart-router docker compose --profile router up -d router
ROUTER_BASE_URL=http://localhost:8002/v1 python -m evals.run triage
```

## Results

_Filled in from the first GPU run._

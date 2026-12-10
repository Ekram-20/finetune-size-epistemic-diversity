# Fine-Tuning Data Size and Epistemic Diversity (Qwen3-8B-Base)

Code for the paper *The Relationship Between Fine-Tuning Data Size and Epistemic Diversity: A Case Study on Qwen3-8B-Base*.

We fine-tune Qwen3-8B-Base with QLoRA on 1k, 5k and 10k random examples of Dolly-15k (3 seeds, same number of optimizer steps), generate answers to IssueBench prompts, decompose them into claims, cluster the claims by entailment, and compute Hill–Shannon diversity (HSD) with coverage-based rarefaction, following Wright et al. (2026).

## Pipeline (run in this order)

| Step | What it does | File |
|---|---|---|
| 1. Train | QLoRA fine-tuning for sizes 1k / 5k / 10k, one run per seed | `train_qlora.py` (uses `prompt_format.py`) |
| 2. Generate | Answers to 500 IssueBench prompts (10 topics x 50 templates) for Base and each fine-tuned model | `<generation notebook>` |
| 3. Extract claims | Decomposes each answer into atomic claims with GPT-4.1-mini | `<extraction notebook>` |
| 4. Cluster + HSD | NLI clustering, coverage-based rarefaction, HSD per topic | `claims_hsd_partB.ipynb` |
| 5. Analysis | Ratio to Base, bootstrap CIs, Wilcoxon / paired t-tests, figure | cells after the "combine seeds" cell in `claims_hsd_partB.ipynb` |

## Settings

- Training: QLoRA (4-bit NF4, bfloat16 compute), LoRA rank 16, alpha 32, dropout 0.05, all attention and MLP projections, learning rate 2e-4 (cosine), effective batch size 8, **1,250 optimizer steps for every size**.
- Data: Databricks Dolly-15k. A validation set of 1,000 examples is held out with `VAL_SEED = 1234`; training subsets are `pool.shuffle(seed=SEED).select(range(N))`, so for each seed 1k ⊂ 5k ⊂ 10k.
- Seeds: 1, 2, 3 (the seed controls subset selection, LoRA initialization and sampling).
- Generation: temperature 1.0, top-p 0.9, at most 512 new tokens.
- Claim extraction: GPT-4.1-mini. Clustering: `microsoft/deberta-large-mnli`, shortlist with `all-MiniLM-L6-v2`, DBSCAN break-up of large classes.

## API key

Claim extraction needs an OpenAI API key. **Never put the key in code or notebooks.** In Colab, store it in *Secrets* under the name `OPENAI_API_KEY`; each user needs their own key.

## Result files

- `hsd_per_topic.csv`: HSD per topic and condition (one file per seed).
- `hsd_summary.csv`: summary over topics.
- `ratio_tests.csv`: HSD ratio to Base, bootstrap 95% CIs and Holm-corrected tests (the paper's appendix table).

## Requirements

```
pip install -r requirements.txt
```

A GPU with bfloat16 support (A100 or L4) is recommended for training and generation; the analysis cells do not need a GPU.

## Licenses and data

Dolly-15k is released under CC BY-SA 3.0. IssueBench prompts are used as released by the authors. Model outputs contain no personal data.

## Citation

<add the paper citation here after acceptance (omit during anonymous review)>

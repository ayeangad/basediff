# basediff

**Before you swap the model under a working system, basediff tells you which examples that worked will stop working, whether that is more than noise, and gives a SHIP / REVIEW / BLOCK exit code.**

Eval dashboards score each model on its own. basediff is paired: it lines up the old and new model on the same items, counts what broke and what got fixed, measures that against a noise floor, and gates on it. It runs on your machine with the Python standard library; nothing leaves it.

## Quickstart (30 seconds, no GPU)

```bash
pip install git+https://github.com/ayeangad/basediff     # no dependencies
basediff demo           # writes example files to ./basediff-demo and compares them
```

`basediff demo` runs this command on the files it writes (from a clone, the same files are in `examples/toolcall/`):

```bash
basediff compare examples/toolcall/old.jsonl examples/toolcall/new.jsonl \
    --gold examples/toolcall/gold.jsonl --scorer tool-call --slice-by kind \
    --floor examples/toolcall/old_seed2.jsonl --html report.html --show 1
```

```
keys           gold `gold`; old `pred`; new `pred`; scorer tool-call; matched by `id`
items          400
accuracy       old 84.0%  new 90.2%  (change +6.2%, 95% CI +1.5% to +10.8%)
fixed          62
broken         37  (9.2% of all items, 95% CI 6.8%-12.5%; 11.0% of the 336 the old model got right)
same mistake   1  (2% of the old model's mistakes)
floor          1 broken between old and the floor run (0.2%, 95% CI 0.0%-1.4%)
McNemar p      0.0154
why it broke   wrong value in `from` (13); missing call (12); wrong value in `city` (9); wrong tool (3)   [first problem per item]
parts wrong    tool 15, arg from 13, arg to 13, arg city 9   [an item can have several]
where          kind=multi: 17/79 broken (21.5% vs 6.2% elsewhere, Holm p 0.00051)
verdict        BLOCK
  accuracy  pass       accuracy change +6.2% [+1.4%, +11.1%], margin -2.0%
  noise     fail       broken 9.2% vs floor 0.2%: excess +9.0% [+6.0%, +11.9%], tolerance 2.0%
  slices    fail       breaking clearly above 5% over the floor in: kind=multi
broken examples (1 of 37; --show N for more, --html for all)
  id 5  [wrong value in `city`]
    expected  [{"name": "get_weather", "arguments": {"city": "Chennai"}}]
    old       <tool_call> {"name": "get_weather", "arguments": {"city": "Chennai"}} </tool_call>
    new       <tool_call> <function=get_weather> <parameter=city> Jaipur </parameter> </function> </too…
wrote          html: report.html
```

The demo data is synthetic (`examples/toolcall/make_demo.py`): the new model is 6 points better overall but drops the second call on multi-call requests and swaps units on conversions. The predictions are raw Qwen output, `<tool_call>` JSON blocks for the old model and the qwen3_coder XML form for the new one.

`report.html` is one self-contained file (no network requests) with the verdict, where it breaks, slices, and every broken, fixed or repeated-mistake item side by side:

![basediff HTML report](docs/report.png)

## Inputs

The everyday case is three files and no flags:

```bash
basediff compare old.jsonl new.jsonl --gold gold.jsonl
```

- **Formats:** JSONL, a JSON array of objects, or CSV/TSV (by extension).
- **Matching:** rows are matched by `id` (`3000` and `"3000"` match; another column with `--id-key`). If no file has ids, rows are matched by line order and the counts must agree. A gold id with no prediction stops the run (a join bug must not look like a regression) unless you pass `--allow-missing`.
- **Keys:** detected and printed on the first line: gold from `gold`, `expected`, `label`, `target`, `answer`, `output`; predictions from `pred`, `prediction`, `response`, `completion`, `output`, `answer`, `raw`, `text`, `content`. Override with `--gold-key` and `--pred-key`.
- **No gold file:** gold can be a column in the old model's file.
- **One file with both models:** `basediff compare both.jsonl` reads columns `old` and `new` (or `--old-key base --new-key tuned`); giving the same file twice with one key is an error, since nothing could differ.
- **Provider responses:** a saved OpenAI chat completion or Responses object, or a message made of content blocks (`{"type": "message", "content": [...]}`), is unwrapped to its text (or its tool calls).
- **Already scored:** rows with `id` and `correct` (true/false; from an LLM judge, unit tests or human review) work with `--scorer given`; no gold or answer column needed.
- **In the terminal:** the first 3 broken items are printed with expected, old and new answers (`--show N`, `--show 0` to hide); `--html` shows all of them.

| `--scorer` | Correct when | Says what broke |
|---|---|---|
| `normalized` (default) | same answer ignoring case, whitespace and punctuation around it (`Paris.` = `paris`); `"5"` = `5`, `"true"` = `true` | — |
| `exact` | same trimmed string | — |
| `contains` | the gold answer appears inside the answer after the same normalising (`The capital is Paris.` contains `paris`); a substring test, so `4` is also found in `14` | — |
| `json-fields` | every gold field (or `--fields a,b`) matches; JSON is pulled out of raw text | which field |
| `tool-call` | same calls, order-insensitive; OpenAI, `{"name","arguments"}`, Qwen `<tool_call>` JSON or qwen3_coder XML | no call, wrong tool, missing call, missing / extra argument, wrong value in an argument |
| `given` | the row already has `correct: true/false` | — |
| `file.py:fn` | your function `fn(pred, gold)` returns a bool or `{part: bool}` | the parts you return |

`--strict-types` turns off type coercion. `--slice-by col …` slices by any gold column (default: a `slices` dict if present).

## How the gate decides

Three checks, each pass, borderline or fail. Any fail is BLOCK, any borderline is REVIEW, otherwise SHIP.

- **accuracy**: the new model is not worse by more than `--tolerance` (default 2 points): paired 95% CI of the change.
- **noise**: how much breaking is normal. Give one of
  - `--floor FILE`: the old model run again on the same items (another seed for a fine-tune, a second sample for an API model). The check is on the paired excess, broken (old→new) minus broken (old→floor), against `--tolerance`.
  - `--max-broken 0.02`: a budget: "I accept up to 2% of items breaking".
  - neither: the best possible verdict is REVIEW, and it says so.
- **slices**: a slice blocks if its breaking is clearly above `--slice-tolerance` (default 5 points) over the noise level, using a multiple-comparison-adjusted CI.

A pass always needs the whole confidence interval on the right side, and the gate's intervals (Bonett-Price adjusted for paired differences, Wilson for rates) keep a real width even when nothing broke, so a small test set lands on REVIEW, never SHIP: 15 items with zero broken is REVIEW; 600 is SHIP. When it is too close to call, the output estimates how many items would settle it.

Exit codes: `0` SHIP, `1` REVIEW, `2` BLOCK, `64` usage or input error. Also `--json` (with `schema_version`), `--md` for a pull-request comment.

In CI (any non-zero exit fails the step, so REVIEW stops it too; allow it with `|| [ $? -eq 1 ]`):

```yaml
- run: pip install git+https://github.com/ayeangad/basediff
- run: basediff compare preds/old.jsonl preds/new.jsonl --gold eval/gold.jsonl --floor preds/old_run2.jsonl --md basediff.md
```

## Case study: rebuilding a payments specialist on a new base

A specialist is a small model fine-tuned for one job. When a better base model ships (Qwen2.5 → Qwen3 → …), the specialist must be rebuilt on it. That rebuild can quietly break cases the old model got right, while the overall score goes up. This study rebuilt one six ways and audited each rebuild example by example. Everything ran on a laptop (GTX 1650 Ti, 4 GB) for $0.

### Results

Task: extract 7 fields from messy synthetic payments-ops tickets. The old specialist runs on Qwen2.5-0.5B; every rebuild runs on Qwen3-0.6B. After launch, one risk rule changed (threshold 50k → 25k) and new ticket formats appeared. Comparisons are paired, with 95% CIs. A "rule-change ticket" is one whose risk label differs between the old and new threshold. Full tables: [`results/table.md`](results/table.md). Write-up: [`docs/REPORT.md`](docs/REPORT.md).

**test_id (600 tickets).** The old specialist scores 62.3%. Retraining it with another seed flips 2.0% of tickets, which is the noise floor.

| Rebuild on Qwen3 | Human labels | Accuracy | Negative flips | Copies old errors | Right on rule-change tickets (old model: 2%) |
|---|---|---|---|---|---|
| Prompt only (zero-shot / 3-shot) | 0 | 0% / 3.3% | — | — | 0% |
| Train on old model's logs (R2) | 0 | 56.5% | 9.0% | 80% | 0% |
| … with soft labels (R2-KD) | 0 | 57.0% | 8.7% | 79% | 0% |
| … rule-filtered (R3) | 0 | 55.2% | 11.2% | 66% | 0% |
| … + 200 low-confidence labels (R4) | 200 | 59.2% | 11.0% | 61% | 0% |
| … + 200 random labels (R4-rand) | 200 | 59.8% | 8.8% | 64% | 5% |
| Full relabel of log inputs (R1-log) | 1,500 | **73.2%** | **13.2%** | 22% | 82% |

**test_drift (200 tickets in new formats).** The old specialist scores 33.5%. R1-log reaches 69.0% and R4 reaches 59.5%: 200 labels recover 73% of the full relabel's gain.

**Takeaways**
1. Fine-tuning still matters at this size: prompting the new base alone scores 0–3%.
2. Rebuilding from the old model's logs scores *below* the old model. It copies its mistakes, including its misses on the 56 tickets the rule change affects.
3. The best rebuild gains 11 points but breaks 79 tickets: 13.2% of all tickets (6× the seed noise), or 21.1% of the 374 the old model got right. Net accuracy hides this; the per-example diff does not. Under the study's pre-registered gate, every rebuild is BLOCK on test_id.
4. A small label budget goes a long way where the business changed (new formats). On old formats it does not fix the rule-change tickets, where the logs repeat the old model's wrong answer many times.
5. No rebuild loses general ability (ARC-Easy, all changes within CI of 0).

**Limits:**
- one synthetic task;
- 0.5–0.6B models;
- one seed per rebuild;
- human labels simulated with generator gold;
- the old specialist sits below its planned accuracy (62% vs a target of 80–90%; see `docs/log.md` D14);
- the rule-change column measures accuracy on those 56 tickets only. It does not show *why*: the old model's 2% does not mean it applied the old threshold (it mostly missed the new-beneficiary rule altogether), and a rebuild can score well there by flagging new beneficiaries too often, which costs it elsewhere.

The hypotheses were pre-registered (git tag `prereg`): 2 supported, 4 not supported, 2 partly supported. All are reported in the write-up.

### How the study works

```
gold_train ──► A (Qwen2.5 + LoRA) ──► A's logs on 1,500 production inputs (+ top-20 log-probs)
                                            │
                     validators.py ─────────┤  rule checks (R3)
                     recipes.py ────────────┤  confidence-based label selection (R4)
                                            ▼
              R1-log · R2 · R2-KD · R3 · R4 · R4-rand   (Qwen3 + LoRA)
                                            │
          eval/diff.py: fixes, negative flips, copied errors, per-slice, vs A→A' seed floor
          eval/stats.py: Wilson CIs, exact McNemar, paired bootstrap, Holm
                                            ▼
                              results/table.md · results/summary.json
```

| Path | What it does |
|---|---|
| `basediff/data_gen.py` | Synthetic tickets: ambiguous purpose codes, held-out wordings, interacting risk rules, policy drift |
| `basediff/train.py` | LoRA SFT, loss on answer tokens only; optional KL to the old model's top-20 (R2-KD) |
| `basediff/generate.py` | Batched greedy generation; can save top-k log-probs |
| `basediff/validators.py` | Cheap rule checks on logged answers (no model) |
| `basediff/recipes.py` | Builds each rebuild's training file from the old model's logs |
| `basediff/eval/` | Scoring, migration diff, paired statistics, off-task (ARC-Easy) |
| `basediff/report.py` | Rebuilds every table from saved predictions (CPU, ~15 s) |
| `scripts/overnight.sh` | The whole GPU pipeline as one resumable queue |
| `docs/log.md` | Every decision, finding and the pre-registration |

### Reproduce it

The predictions are in `examples/payments/` (the study's test_id gold and five models), so the audit reruns from a fresh clone:

```bash
basediff diff --old examples/payments/A.jsonl --new examples/payments/R1-log.jsonl \
    --gold examples/payments/gold.jsonl --floor examples/payments/A_prime.jsonl
```

`basediff diff` is `compare` with the study's seven graded fields and its pre-registered gate (`basediff/eval/verdict.py`, unchanged so `results/table.md` reproduces). It prints 600 tickets, 144 fixed, 79 broken, 49 same mistake, BLOCK.

The full pipeline needs the study extras and a GPU:

```bash
uv venv --python 3.12 && uv pip install -r requirements.lock && uv pip install -e ".[study]" --no-deps
python -m basediff.data_gen --out data      # synthetic data (seeded; hashes in data/MANIFEST.json)
pytest                                       # fast tests; `pytest -m slow` checks no row is truncated
bash scripts/overnight.sh                    # train, generate logs, rebuild, evaluate (~8 h on a 4 GB GPU)
python -m basediff.report                   # tables -> results/
```

Or with make: `make data`, `make test`, `make queue`, `make report`.

**Hardware notes (GTX 1650 Ti):**
- Train and evaluate in **fp32**: fp16 autocast measured about 4× slower on this card.
- Qwen3 training uses micro-batch 2; generation uses batch 2–6 depending on prompt length, because of the fp32 KV cache.
- Details in `docs/log.md` D1, D11 and D12.

## Prior work

This builds on, and does not claim novelty over:
- adapter transfer across base versions: Trans-LoRA (NeurIPS 2024), PortLLM, Lin et al. 2025;
- negative flips in model updates: Yan et al. (CVPR 2021), Xie et al. (ACL 2021), Apple's MUSCLE (arXiv 2407.09435).

What's new here: a per-example audit that compares practical rebuild recipes on production logs, with copied-error measurement and a seed-noise floor.

## License

MIT, see [LICENSE](LICENSE).

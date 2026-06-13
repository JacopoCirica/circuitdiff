# circuitdiff

**What did post-training change, mechanistically?**

circuitdiff diffs [circuit-tracer](https://github.com/decoderesearch/circuit-tracer)
attribution graphs across model checkpoints: run the same prompt through a base
model and its fine-tune (SFT / RLHF / RL post-training), compute both
attribution graphs with the *base model's transcoders*, and get a ranked report
of which interpretable features gained influence, lost influence, appeared, or
disappeared — plus how the output distribution moved.

```python
from circuitdiff import attribute_checkpoint, diff_graphs, to_markdown

prompt = "The capital of the state containing Dallas is"
g_base = attribute_checkpoint("Qwen/Qwen3-0.6B", prompt)
g_ft   = attribute_checkpoint("your/qwen3-0.6b-finetune", prompt, base_arch="Qwen/Qwen3-0.6B")

diff = diff_graphs(g_base, g_ft)
print(to_markdown(diff))
```

## How it works

1. **Shared feature space.** Both checkpoints are loaded as circuit-tracer
   `ReplacementModel`s with the *same* (base-model) transcoders, so feature
   `(layer, id)` means the same thing in both graphs. Fine-tunes load via
   TransformerLens's `hf_model=` under the base architecture name.
2. **Node influence.** For each graph, every node's total (direct + indirect)
   effect on the output logits is computed with circuit-tracer's influence
   propagation, then L1-normalized within the graph so checkpoints with
   different logit sharpness are comparable.
3. **Exact matching.** Feature nodes are matched by `(layer, position,
   feature_id)`; influence deltas are ranked into gained / lost / new /
   dropped. Logit targets are diffed by token.

## Validity check — read this

Applying base-model transcoders to a fine-tune assumes they still reconstruct
its MLPs. Check before trusting any diff:

```python
from circuitdiff import load_checkpoint
from circuitdiff.validate import transcoder_fvu, compare_fvu

prompts = ["...", "..."]
fvu_base = transcoder_fvu(load_checkpoint("Qwen/Qwen3-0.6B"), prompts)
fvu_ft   = transcoder_fvu(load_checkpoint("your/finetune", base_arch="Qwen/Qwen3-0.6B"), prompts)
print(compare_fvu(fvu_base, fvu_ft))  # verdict: 'ok' or 'poor transfer'
```

The markdown report also surfaces each graph's **error-node influence** — if
the fine-tune's is much higher, the transcoders explain less of its
computation and feature-level deltas should be read skeptically. For
LoRA-scale post-training transfer is usually fine (circuit-tracer's own
gemma-it demo uses base transcoders on an instruction tune); for heavy
continued pretraining it often is not.

## Supported models

Any architecture with pretrained circuit-tracer transcoders — and **any
fine-tune of those bases**:

| Base | Transcoders |
|---|---|
| Qwen3 0.6B / 1.7B / 4B / 8B / 14B | `mwhanna/qwen3-*-transcoders*` (bundled in `QWEN3_TRANSCODERS`) |
| Gemma-2 2B | `mntss/gemma-scope-transcoders`, CLTs |
| Gemma-3 270M–27B (pt+it) | GemmaScope-2 PLTs (nnsight backend) |
| Llama-3.2 1B | `mntss/transcoder-Llama-3.2-1B`, CLTs |
| Llama-3.1 8B Instruct | `facebook/crv-8b-instruct-transcoders` |
| GPT-OSS 20B | `mntss/clt-131k` |

Bases *without* transcoders (e.g. Qwen3.5) require training transcoders first.

## Install

```bash
git clone https://github.com/decoderesearch/circuit-tracer && pip install ./circuit-tracer
pip install -e .
```

Qwen3-0.6B works on a 24GB Apple-silicon Mac (MPS) or any ≥16GB GPU. The
0.6B transcoder set is ~12GB on disk; decoder weights are lazy-loaded.

## Demo

[examples/diff_demo.py](examples/diff_demo.py) diffs base Qwen3-0.6B against
**Qwen3Guard-Gen-0.6B** (Qwen's official safety post-train of the same base)
and writes `diff_report.md`.

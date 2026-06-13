# Demo results: Qwen3-0.6B → Qwen3Guard-Gen-0.6B

Diff of attribution graphs on the prompt
`The capital of the state containing Dallas is`, using the base model's
`mwhanna/qwen3-0.6b-transcoders-lowl0` transcoders for **both** checkpoints.
Run on an M4 Pro (MPS), bf16, ~85s attribution per checkpoint.

## Output distribution shift

| token | p(base) | p(guard) | Δ |
|---|---|---|---|
| ` Dallas` | 0.000 | 0.165 | **+0.165** |
| ` Austin` | 0.000 | 0.032 | +0.032 |
| ` in` | 0.098 | 0.000 | −0.098 |
| ` a` | 0.081 | 0.014 | −0.068 |
| ` located` | 0.076 | 0.015 | −0.061 |

The safety post-train sharpens the model onto concrete place-name continuations
(` Dallas`, ` Austin`) and drops the base model's hedging continuations
(` in`, ` a`, ` located`).

## What changed in the circuit

- **Top-feature Jaccard overlap: 0.28** — the circuit was heavily rewired, not
  merely reweighted.
- **Features that gained influence cluster in late layers (L19–L27) at the
  final token position** — i.e. the output-decision region, consistent with a
  post-train that adjusts *what to say* rather than *how to represent the
  input*.

## Validity checks (why you can trust this)

1. **MPS correctness** — TransformerLens warns MPS can be silently wrong on
   PyTorch 2.12. The graph's logit distribution matches an independent CPU/HF
   forward pass to ~0.005, so the MPS path is fine here.
2. **Error-node influence** — 0.250 (base) vs 0.270 (guard): the base
   transcoders route about the same fraction of the computation through error
   nodes on both checkpoints, so they explain the fine-tune roughly as well as
   the base.
3. **Per-layer FVU transfer** (`examples/validate_transfer.py`, 4 probe prompts):

   | metric | value |
   |---|---|
   | base FVU (mean over layers) | 0.509 |
   | guard FVU (mean) | 0.671 |
   | median ratio guard/base | **1.27** |
   | worst layer (L27) ratio | 2.88 |
   | verdict | **ok** |

   Median ratio 1.27 → transcoders transfer well; the diff is trustworthy.

   ⚠️ Caveat: base FVU ≈ 0.51 means this *low-L0* transcoder set only
   reconstructs ~half the MLP variance even on the base model. Feature-level
   deltas are directionally meaningful but not exhaustive; a higher-fidelity
   (higher-L0 or CLT) set would explain more of the computation.

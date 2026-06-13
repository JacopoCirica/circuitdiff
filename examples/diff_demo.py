"""Demo: what did Qwen's safety post-training do to the circuit?

Diffs attribution graphs of Qwen3-0.6B (base) vs Qwen3Guard-Gen-0.6B (an
official safety-classifier post-train of the same base) on the same prompt,
using the base model's transcoders for both.
"""

import sys

import torch
from circuit_tracer.graph import Graph

from circuitdiff import attribute_checkpoint, diff_graphs, to_markdown
from circuitdiff.validate import compare_fvu, transcoder_fvu

BASE = "Qwen/Qwen3-0.6B"
FINETUNE = "Qwen/Qwen3Guard-Gen-0.6B"
PROMPT = "The capital of the state containing Dallas is"
DEVICE = torch.device(sys.argv[1]) if len(sys.argv) > 1 else None

print("=== attribution: base ===", flush=True)
graph_a = attribute_checkpoint(
    BASE, PROMPT, device=DEVICE, batch_size=128, graph_path="base_graph.pt", verbose=True
)

print("=== attribution: finetune ===", flush=True)
graph_b = attribute_checkpoint(
    FINETUNE, PROMPT, base_arch=BASE, device=DEVICE, batch_size=128,
    graph_path="guard_graph.pt", verbose=True,
)

diff = diff_graphs(graph_a, graph_b, name_a="qwen3-0.6b", name_b="qwen3guard-0.6b")
report = to_markdown(diff)
with open("diff_report.md", "w") as f:
    f.write(report)
print(report[:2000])
print("\nwrote diff_report.md")

"""Smoke test: attribution graph for base Qwen3-0.6B on this machine."""

import time

from circuitdiff import attribute_checkpoint

PROMPT = "The capital of the state containing Dallas is"

t0 = time.time()
graph = attribute_checkpoint(
    "Qwen/Qwen3-0.6B",
    PROMPT,
    batch_size=128,
    verbose=True,
    graph_path="/Users/jacopocirica/Desktop/circuitdiff/examples/base_graph.pt",
)
print(f"[{time.time()-t0:.0f}s] attribution done", flush=True)
print("active features:", graph.active_features.shape)
print("adjacency:", graph.adjacency_matrix.shape)
print("top logits:", [t.token_str for t in graph.logit_targets][:5])
print("saved base_graph.pt")

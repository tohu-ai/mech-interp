"""Build an attribution graph with circuit-tracer, for notebook 07.

circuit-tracer needs an older `transformers` than the rest of this project, so it never runs in the project's
environment. The notebook runs this script in an isolated one, made on the fly by uv:

    uv run --isolated --no-project --python 3.11 --with "circuit-tracer @ git+...@<commit>" \
        python scripts/build_graph.py --model Qwen/Qwen3-0.6B \
        --transcoders mwhanna/qwen3-0.6b-transcoders-lowl0 --prompt "Fact: the capital of Texas is" \
        --slug texas --out notebooks/graphs

It writes <out>/<slug>.json (circuit-tracer's pruned graph: nodes, edges, and the prompt's tokens) and
<out>/graph-metadata.json, which the notebook reads with plain json, and which circuit-tracer's own viewer
serves (`circuit-tracer start-server --graph_file_dir <out>`).

One deliberate change from circuit-tracer's defaults: no start token. circuit-tracer puts a special token in
front of every prompt, so the first real word doesn't sit at position 0, where activations are unusually large.
Qwen3 is trained without one and answers worse with it: P(" Austin" | "Fact: the capital of Texas is") falls
from 0.61 to 0.23 with <|im_end|> in front, and California's answer stops being Sacramento. A graph should
explain the model as it is, so the prompt goes in exactly as Qwen3 reads it. Position 0 is then the first word,
which works as the model's attention sink (notebook 05), and circuit-tracer leaves position 0's features out of
the graph either way.
"""

import argparse
import time

import torch
from circuit_tracer import ReplacementModel, attribute
from circuit_tracer.utils.create_graph_files import create_graph_files
from circuit_tracer.utils.hf_utils import load_transcoder_from_hub


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--transcoders", required=True, help="a Hugging Face repo of transcoders for that model")
    p.add_argument("--prompt", required=True)
    p.add_argument("--slug", required=True, help="the graph's name: <out>/<slug>.json")
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-feature-nodes", type=int, default=7500)
    p.add_argument("--node-threshold", type=float, default=0.8)
    p.add_argument("--edge-threshold", type=float, default=0.98)
    args = p.parse_args()

    start = time.time()
    transcoders, _ = load_transcoder_from_hub(args.transcoders, dtype=torch.float32, lazy_encoder=True, lazy_decoder=True)
    model = ReplacementModel.from_pretrained_and_transcoders(args.model, transcoders, dtype=torch.float32)

    # No start token (see above): hand over the prompt's own token ids, and stop circuit-tracer adding one.
    ids = model.tokenizer(args.prompt, add_special_tokens=False).input_ids
    model.ensure_tokenized = lambda prompt: torch.as_tensor(prompt, dtype=torch.long, device=model.cfg.device)

    graph = attribute(prompt=ids, model=model, batch_size=args.batch_size, max_feature_nodes=args.max_feature_nodes)
    create_graph_files(graph_or_path=graph, slug=args.slug, scan_name=None, output_path=args.out,
                       node_threshold=args.node_threshold, edge_threshold=args.edge_threshold)
    print(f"{args.slug}: {len(ids)} tokens, {graph.active_features.shape[0]} active features, "
          f"written to {args.out}/{args.slug}.json in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()

# Muse Glimmer via Ollama (PoC)

This branch serves Meta’s official **Metal DFlash** Muse Glimmer `.pte` through `ollama run` / `/api/generate`. It spawns Muse’s existing `muse_glimmer_worker` (ExecuTorch 1.5 + MLX). It does **not** build ExecuTorch or XNNPACK into Ollama.

The XNNPACK / Llama 3.2 1B experiment lives on `poc/executorch-engine`, not here.

## Prerequisites

- A built `muse_glimmer_worker` from ExecuTorch 1.5 (`examples/models/muse-glimmer`, MLX preset)
- `mlx.metallib` next to that binary
- Official PTE: `muse-glimmer-k-quant-17G-128K-text-dflash-metal`

```sh
export OLLAMA_ET_GLIMMER_WORKER=/path/to/muse_glimmer_worker
export OLLAMA_LOAD_TIMEOUT=15m
```

If `OLLAMA_ET_GLIMMER_WORKER` is unset, the runner also looks next to `lib/ollama` and at `~/Development/experiments/executorch/cmake-out/examples/models/muse-glimmer/muse_glimmer_worker`.

## Create and run

Same knobs as MLX Glimmer. Chat uses the in-tree `glimmer` renderer (Go), not a HuggingFace Jinja `TEMPLATE`.

```
FROM ./muse-glimmer-k-quant-17G-128K-text-dflash-metal
RENDERER glimmer
PARSER glimmer
```

The directory needs a `.pte` plus `tokenizer.json`. If you omit them, create infers **`RENDERER glimmer` only** when `tokenizer.json` contains Glimmer specials (`<|start|>`, `<|message|>`, `<|eom|>`, `<|eot|>`, `<|end_of_text|>`). It does not infer `PARSER` — that advertises tools/thinking the ET worker does not implement yet. The runner selects Muse’s worker from `Config.Renderer == glimmer` (or, for older manifests, those tokenizer specials), not from the model tag name.

```sh
ollama create muse-glimmer-et -f Modelfile
ollama run muse-glimmer-et
```

Sampler knobs honored by the worker: `temperature` and `num_predict`.

On an M5 Max this path measured ~52 tok/s on a coding prompt (Meta’s published DFlash average is 50.2).

# ExecuTorch engine (PoC)

This is a proof-of-concept runner that loads one pre-exported `.pte` and streams tokens through the existing Ollama generate API. Other models still use llama.cpp or MLX.

It does not convert GGUF, export PyTorch graphs inside the daemon, or implement embeddings, tools, grammar, logprobs, or speculative decode.

## Build

Requires Python 3.10–3.12 with `torch` and `pyyaml` (ExecuTorch's kernel codegen), plus a C++17 toolchain.

```sh
cmake -B build . -DOLLAMA_ET=ON
cmake --build build --parallel 8
```

Without `-DOLLAMA_ET=ON` the default Ollama build is unchanged.

To use a local ExecuTorch checkout (the directory name must be `executorch`):

```sh
export OLLAMA_ET_SOURCE=/path/to/executorch
cmake -B build . -DOLLAMA_ET=ON
```

The runner library is installed next to the other native payloads at `build/lib/ollama` (`libetrunner.dylib` / `libetrunner.so` / `etrunner.dll`).

## Get a Llama 3.2 1B `.pte`

Off-the-shelf (no export):

```sh
hf download executorch-community/Llama-3.2-1B-ET \
  llama3_2-1B.pte tokenizer.model \
  --local-dir ./llama3.2-1b-et
```

That is the ExecuTorch community XNNPACK export of Llama 3.2 1B (~2.4 GB) plus `tokenizer.model`.

Or export once, offline. XNNPACK CPU is enough for this PoC.

```sh
python -m executorch.extension.llm.export.export_llm \
  --model llama3_2 \
  --output llama.pte
```

Keep the matching HuggingFace `tokenizer.json` or SentencePiece `tokenizer.model` next to the `.pte`. Include model metadata (`get_bos_id`, `get_eos_ids`, `get_max_context_len`) during export if the runner needs it. See [Running LLMs with C++](https://docs.pytorch.org/executorch/stable/llm/run-with-c-plus-plus.html).

## File layout

```
llama3.2-1b-et/
  model.pte          # or llama.pte
  tokenizer.json     # or tokenizer.model
```

Create an Ollama model from that directory. Chat templates stay in Go (same as MLX), so set `TEMPLATE` in the Modelfile if you want formatted chat.

```
FROM ./llama3.2-1b-et
TEMPLATE """{{ .Prompt }}"""
```

```sh
ollama create llama3.2-et -f Modelfile
```

`FROM` a directory that contains a `.pte` plus tokenizer. Ollama stores the files as-is and tags the model as ExecuTorch. GGUF models are not converted.

## Run

```sh
ollama run llama3.2-et
```

Or:

```sh
curl http://127.0.0.1:11434/api/generate -d '{
  "model": "llama3.2-et",
  "prompt": "Hello",
  "stream": true
}'
```

The scheduler routes only models tagged as ExecuTorch / `.pte` to this client. The subprocess is:

```
ollama runner --et-engine --model <name> --port <n>
```

Sampler knobs honored by the PoC: `temperature` and `num_predict` (`max_new_tokens`). Everything else is ignored.

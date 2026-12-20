# vLLM and streaming chat

InferGrid speaks HTTP to a separate inference engine. Its Python package requires no model-serving dependencies. Use one engine per gateway. Configure additional models with [dedicated pools](gateway.md#multiple-models-and-tenant-controls). A worker can be a local port, a DNS name with a port, or an IPv4 address with a port. Use only trusted networks. The gateway has no authentication or TLS and listens on loopback by default.

## Run an Apple Silicon worker

Follow the [vLLM Metal installation guide](https://docs.vllm.ai/projects/vllm-metal/en/stable/installation/). Run the server natively on a Mac with Metal access.

```sh
vllm serve mlx-community/Qwen2.5-0.5B-Instruct-4bit --host 127.0.0.1 --port 8000 --max-model-len 2048
```

For a different model, set the same served name on the engine and on the InferGrid command with `--model`. These examples use the default name.

```sh
python3 -m infergrid observe --backend vllm
python3 -m infergrid benchmark --backend vllm --endpoint 8000 --clients 1 4 --requests 20
python3 -m infergrid serve --engine vllm --workers 8000 --concurrency 4
```

With the gateway running, send the same workload to its default port.

```sh
python3 -m infergrid benchmark --backend gateway --clients 1 4 --requests 20
```

For independent workers, use `compare --engine vllm --workers worker-a:8000 worker-b:8000 --routes round-robin adaptive`. The gateway selects a worker for each whole request. The engine retains control of token batching.

## Streaming contract

Both engines support the existing InferGrid `/api/generate` input format and a streaming subset of OpenAI chat completions. Use one user message with text content, temperature zero, and a maximum of 1–1024 output tokens. The gateway rejects unsupported fields. This example targets the default vLLM model.

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mlx-community/Qwen2.5-0.5B-Instruct-4bit","messages":[{"role":"user","content":"Say hello."}],"stream":true,"max_tokens":16,"stream_options":{"include_usage":true}}'
```

The adapter requests final token usage and requires a finish reason and a final `[DONE]`. Empty role events do not count toward TTFT. Missing server load, prefill, decode and cache counters stay blank. Adaptive routing can estimate decode speed from text arrival times, which include transport effects.

For a fair comparison, record the model revision, tokenizer, quantization, hardware, concurrency and cache state. An Ollama GGUF run and a vLLM MLX or FP16 run are useful integration checks, but their differences cannot be attributed solely to either engine.

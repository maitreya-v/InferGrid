# Inference profiling

## Ollama measurements

These medians come from five trials per case with `qwen2.5:0.5b` on a MacBook Air M5. The client measures time to first token (TTFT) using the first nonempty text chunk.

| Input tokens | Output tokens | Prefill | First text | Decode | Total |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 56 | 16 | 17.4 ms | 19.1 ms | 67.3 ms | 87.3 ms |
| 441 | 16 | 60.6 ms | 62.1 ms | 68.1 ms | 130.7 ms |
| 56 | 64 | 17.1 ms | 18.8 ms | 279.6 ms | 298.4 ms |
| 441 | 64 | 60.7 ms | 62.5 ms | 280.9 ms | 344.2 ms |

Longer prompts delayed the first text by about 43 ms. Generating 48 extra tokens added about 212 ms to decoding. Ollama reused 24–28 input tokens per request in these trials.

**Concurrent requests.** Sending two requests together barely changed aggregate throughput, from 202.4 to 205.0 output tokens/s. Within each pair, the median time to first text was 18.8 ms for the faster request and 174.2 ms for the slower one. The gap is consistent with queueing. The client did not measure server queue time directly.

**Two parallel slots.** In a follow-up with `OLLAMA_NUM_PARALLEL=2`, both requests began streaming before either finished in all 10 trials. The pair took 199.1 ms concurrently versus 317.7 ms in sequence. Aggregate throughput rose from 201.5 to 321.4 output tokens/s. The median individual request took 199.0 ms concurrently versus 158.1 ms in sequence.

**Model loading.** Median time to first text fell from 306.4 ms after unloading the model to 27.7 ms with the model resident. The warm requests also reused 28 cached tokens.

## Watch one answer

From the InferGrid folder, run the following with Python 3.10+ and local Ollama. There are no Python packages to install. The client only contacts the local server.

```sh
python3 -m infergrid observe
```

If Ollama is offline, start `ollama serve` in a separate terminal. Check that `ollama list` shows `qwen2.5:0.5b`.

The prompt asks Qwen to repeat “Inference generates one token at a time.” Open [the recorded CPU trace](../examples/cpu/token_trace.json) to inspect each token.

| Step | What happened in the trace |
| --- | --- |
| Tokenization | The prompt, system message and chat formatting became 43 input tokens. |
| Prefill | Qwen processed the input in 65.0 ms, stored information for later steps in its key-value cache, and produced scores for the first output token. |
| First token | Qwen selected `In` at 65.2 ms. Time to first token is abbreviated TTFT. |
| Decode | Qwen used `In` to predict `ference` at 71.6 ms. It kept feeding back one token at a time. |
| Finish | The period was token 9 at 114.0 ms. Qwen selected the stop token at about 120 ms. |

In [ollama.py](../infergrid/backends/ollama.py), start with `generate()` for the request and `read_stream()` for timing. The client measures time to the first nonempty text chunk as an approximation of TTFT. A chunk can contain multiple tokens. The final Ollama message provides token counts and server durations in nanoseconds. Divide by 1,000,000 for milliseconds.

## Change one thing at a time

```sh
python3 -m infergrid experiment lengths
```

The short prompt asks Qwen to count. The long prompt adds 48 copies of the same sentence. Each input runs with output limits of 16 and 64 tokens. The script warms up Qwen, varies the prompt label to reduce prefix reuse and rotates the test order. Each case runs five times. Use `--repeats 1` for a quick check.

### CPU measurements with llama.cpp

Two requests took about 454 ms each. One started answering in 73 ms. The other took 356 ms to show its first token.

These are medians from [20 warm CPU requests](../examples/cpu/cpu_lengths.csv) using the installed Qwen 2.5 0.5B weights directly through llama.cpp. All answers reached their output limits.

| Input tokens | Output tokens | Prefill | First token | Total |
| ---: | ---: | ---: | ---: | ---: |
| 56 | 16 | 72.4 ms | 72.6 ms | 163.6 ms |
| **441** | **16** | 355.6 ms | **356.0 ms** | **452.6 ms** |
| **56** | **64** | 72.7 ms | **72.9 ms** | **454.1 ms** |
| 441 | 64 | 355.1 ms | 355.5 ms | 759.7 ms |

Read the first two rows together. The extra input delayed the first token by 283 ms. Then compare rows one and three. The extra output added 290 ms to the total while the first token arrived at nearly the same time.

## Test loading and concurrent requests

| Command | What to check |
| --- | --- |
| `python3 -m infergrid experiment pairs` | Send two requests in sequence, then together. Compare the time each request takes with the time to finish both. |
| `python3 -m infergrid experiment starts` | This **unloads Qwen from Ollama before each trial**. Use it when the model is idle. The first measured prompt loads the model. The second measured prompt uses the resident model. |

The following results come from the separate CPU reference run.

- [Model loading](../examples/cpu/cpu_starts.csv) took the median time to first token from 72 ms warm to 293 ms with a fresh model and context. The OS may still cache the file.
- [Concurrent requests](../examples/cpu/cpu_pairs.csv) finished both answers in 355 ms versus 520 ms in sequence. Per-request median latency rose from 260 to 351 ms. Each active request used four CPU threads, so the concurrent run could use more CPU at once.
- **Throughput** counts both answers' actual output tokens divided by elapsed seconds for the whole pair. Here it rose from 123 to 180 tokens/s. That differs from one request's generation rate, which uses only its decode time.

## Reproduce or check the measurements

The saved CPU samples used llama.cpp with greedy selection, a 2,048-token context and cleared prompt state between requests. Ollama may use GPU acceleration, reuse cached tokens or queue simultaneous requests. Keep the two sets of measurements separate. Ollama runs save timestamped CSVs locally in `results/experiments/`. Blank cache counts mean unknown.

```sh
python3 -m infergrid cpu-reference
python3 -m unittest discover -s tests -v
```

The first command is optional and specific to this Mac. It uses the locally installed llama.cpp build bundled with Docker Desktop and Qwen files from Ollama. It checks the library build before loading it, starts no services and writes a new results folder. If Docker Desktop or the model changes, use the Ollama commands above. The second command runs offline tests with simulated Ollama responses.

**Reading order** — [one request](../infergrid/backends/ollama.py), [controlled experiments](../infergrid/benchmarks/experiments.py), then [the actual token loop](../infergrid/backends/llama_cpp.py) in `infer()`. Continue with the [load testing guide](benchmarking.md) to see how waiting changes under load.

[Ollama streaming format](https://docs.ollama.com/api/streaming) · [Usage counters](https://docs.ollama.com/api/usage) · [Model loading and concurrency](https://docs.ollama.com/faq)

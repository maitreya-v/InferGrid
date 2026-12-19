#!/bin/sh
# Populate the mounted model store before exposing the worker.
set -eu
export OLLAMA_HOST=127.0.0.1:11434
ollama serve &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
until ollama list >/dev/null 2>&1; do
    kill -0 "$pid"
    sleep 1
done
ollama show qwen2.5:0.5b >/dev/null 2>&1 || ollama pull qwen2.5:0.5b
kill "$pid"
wait "$pid" || true
trap - EXIT
if [ "${1:-}" = serve ]; then
    export OLLAMA_HOST=0.0.0.0:11434
    exec ollama serve
fi

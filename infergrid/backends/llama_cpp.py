"""Optional offline adapter for one specific arm64 build of llama.cpp.

Ollama users can skip this module. See the public llama.h interface at
https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h
"""

import ctypes as c
from contextlib import contextmanager
import hashlib
from pathlib import Path
import platform
import sys
from time import perf_counter_ns as now


LIB = Path("/Applications/Docker.app/Contents/Resources/model-runner/lib")
BUILD = "7c1f393e62497bc53371e6f6d8a8f484f198a5045094e920e350fcef8377127b"
BLOBS = Path.home() / ".ollama/models/blobs"
WEIGHTS = BLOBS / "sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515"
SYSTEM = BLOBS / "sha256-66b9ea09bd5b7099cbb4fc820f31b575c0366fa439b08245566692c6784e281e"
CONTEXT = 2048


def load_library():
    # Native structs vary by build. Never run the bindings against an unknown ABI.
    library = LIB / "libllama.0.dylib"
    if (sys.platform != "darwin" or platform.machine() != "arm64"
            or not library.is_file() or hashlib.sha256(library.read_bytes()).hexdigest() != BUILD):
        raise RuntimeError("This CPU example requires the original arm64 llama.cpp build ac4cdde. "
                           "Use python3 -m infergrid observe with Ollama instead.")
    if not WEIGHTS.is_file() or not SYSTEM.is_file():
        raise RuntimeError("The original Qwen 2.5 0.5B model files are unavailable. Use Ollama.")
    for name in ("ggml-base", "ggml-blas", "ggml-cpu", "ggml-metal", "ggml"):
        c.CDLL(str(LIB / f"lib{name}.0.dylib"))
    return c.CDLL(str(library))


P, I, S, B = c.c_void_p, c.c_int32, c.c_char_p, c.c_bool


# On Darwin arm64 these large parameter records are passed indirectly. Change
# only the leading fields and preserve the library's remaining defaults verbatim.
class ModelParams(c.Structure):
    _fields_ = [("devices", P), ("overrides", P), ("gpu_layers", I), ("tail", c.c_uint64 * 64)]


class ContextParams(c.Structure):
    _fields_ = [("ctx", c.c_uint32), ("batch", c.c_uint32), ("tail", c.c_uint64 * 64)]


class Batch(c.Structure):
    _fields_ = [("count", I), ("tokens", P), ("embeddings", P), ("positions", P),
                ("seq_counts", P), ("seq_ids", P), ("logits", P)]


@c.CFUNCTYPE(None, I, S, P)
def log_errors(level, message, _):
    if level == 4 and message:
        sys.stderr.write(message.decode(errors="replace"))


@contextmanager
def backend():
    lib = load_library()

    def bind(name, result, *arguments):
        func = getattr(lib, "llama_" + name)
        func.argtypes = list(arguments)
        func.restype = result
        setattr(lib, name, func)

    bind("log_set", None, type(log_errors), P)
    bind("backend_init", None)
    bind("backend_free", None)
    bind("model_default_params", ModelParams)
    bind("context_default_params", ContextParams)
    bind("model_load_from_file", P, S, ModelParams)
    bind("model_free", None, P)
    bind("model_get_vocab", P, P)
    bind("init_from_model", P, P, ContextParams)
    bind("free", None, P)
    bind("set_n_threads", None, P, I, I)
    bind("tokenize", I, P, S, I, P, I, B, B)
    bind("token_to_piece", I, P, I, P, I, I, B)
    bind("vocab_is_eog", B, P, I)
    bind("batch_get_one", Batch, P, I)
    bind("decode", I, P, Batch)
    bind("synchronize", None, P)
    bind("sampler_init_greedy", P)
    bind("sampler_sample", I, P, P, I)
    bind("sampler_free", None, P)
    bind("get_memory", P, P)
    bind("memory_clear", None, P, B)

    lib.log_set(log_errors, None)
    lib.backend_init()
    try:
        yield lib
    finally:
        lib.backend_free()


@contextmanager
def load_model(lib):
    start = now()
    options = lib.model_default_params()
    devices = (P * 1)(None)  # Empty, null-terminated device list keeps all work on CPU.
    options.devices = c.cast(devices, P)
    options.gpu_layers = 0
    model = lib.model_load_from_file(bytes(WEIGHTS), options)
    if not model:
        raise RuntimeError("Could not load the local Qwen model")
    try:
        yield model, (now() - start) / 1e6
    finally:
        lib.model_free(model)


@contextmanager
def context(lib, model):
    start = now()
    options = lib.context_default_params()
    options.ctx = options.batch = CONTEXT
    ctx = lib.init_from_model(model, options)
    if not ctx:
        raise RuntimeError("Could not create a Qwen context")
    try:
        lib.set_n_threads(ctx, 4, 4)
        setup = (now() - start) / 1e6
        vocab = lib.model_get_vocab(model)
        system = SYSTEM.read_text().strip()

        def run(question, limit, gate=None):
            # Match the Qwen chat template, including the system message.
            text = (f"<|im_start|>system\n{system}<|im_end|>\n"
                    f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n")
            lib.memory_clear(lib.get_memory(ctx), True)
            sampler = lib.sampler_init_greedy()
            if not sampler:
                raise RuntimeError("Missing greedy sampler")
            try:
                return infer(lib, ctx, vocab, sampler, text.encode(), limit, gate)
            finally:
                lib.sampler_free(sampler)

        yield run, setup
    finally:
        lib.free(ctx)


def infer(lib, ctx, vocab, sampler, prompt, limit, gate):
    """Prefill once, then feed back one selected token per decode step."""
    tokens = (I * CONTEXT)()
    buf = c.create_string_buffer(1024)
    pieces, ids, stamps = [], [], []
    if gate:
        gate.wait(timeout=10)
    start = now()
    count = lib.tokenize(vocab, prompt, len(prompt), tokens, CONTEXT, False, True)
    if count <= 0 or limit < 1 or count + limit > CONTEXT:
        raise ValueError("Input and output must fit the 2048-token context")
    tokenized = now()
    if lib.decode(ctx, lib.batch_get_one(tokens, count)) != 0:
        raise RuntimeError("Prompt evaluation failed")
    lib.synchronize(ctx)
    prefilled = now()

    for index in range(limit):
        token = lib.sampler_sample(sampler, ctx, -1)
        if lib.vocab_is_eog(vocab, token):
            break
        size = lib.token_to_piece(vocab, token, buf, len(buf), 0, True)
        if size < 0:
            raise RuntimeError("Token piece exceeded buffer size")
        ids.append(token)
        pieces.append(buf.raw[:size])
        stamps.append((now() - start) / 1e6)
        if index + 1 < limit:
            last = I(token)
            if lib.decode(ctx, lib.batch_get_one(c.byref(last), 1)) != 0:
                raise RuntimeError("Next-token evaluation failed")
    end = now()
    if not stamps:
        raise RuntimeError("Qwen stopped before any output tokens")
    return dict(prompt_tokens=count, output_tokens=len(stamps),
                tokenize_ms=(tokenized - start) / 1e6, prefill_ms=(prefilled - tokenized) / 1e6,
                first_ms=stamps[0], after_first_ms=stamps[-1] - stamps[0], total_ms=(end - start) / 1e6,
                text=b"".join(pieces).decode(errors="replace"), stamps=stamps, token_ids=ids,
                pieces=[piece.decode(errors="replace") for piece in pieces], start=start, end=end)

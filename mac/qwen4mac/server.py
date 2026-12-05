"""OpenAI-compatible HTTP server (stdlib only), qwengine-serve style.

Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions
(streaming SSE + unary). One request at a time (the engine is
single-request; a lock serializes). Reasoning is split into
`reasoning_content` like qwengine's server; <tool_call> JSON blocks in
the output are surfaced as OpenAI tool_calls when the request carried
tools. Responses carry a `timings` extension (ttft / total / decode
tok/s) mirroring qwengine-serve's reporting.
"""

from __future__ import annotations

import json
import queue
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import List, Optional

from .autogen import AutoGenerator
from .dflash import DFlash2Drafter, DFlashGenerator
from .generate import Engine, SamplingParams, as_token_ids
from .mtp import MTPGenerator, MTPHead

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def split_reasoning(text: str) -> tuple[str, str]:
    """Return (reasoning, content) splitting on the think block."""
    if "</think>" in text:
        head, _, tail = text.partition("</think>")
        reasoning = head.replace("<think>", "").strip("\n")
        return reasoning, tail
    return text.replace("<think>", "").strip("\n"), ""


def parse_tool_calls(text: str):
    calls = []
    for match in _TOOL_CALL_RE.finditer(text):
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        calls.append(
            {
                "id": "call_" + uuid.uuid4().hex[:24],
                "type": "function",
                "function": {
                    "name": payload.get("name", ""),
                    "arguments": json.dumps(payload.get("arguments", {})),
                },
            }
        )
    return calls


class Backend:
    """Generation backend.

    MLX arrays are tied to the thread that created them: a graph that
    touches checkpoint tensors loaded in the main thread can only be
    evaluated there ("There is no Stream(cpu, 0) in current thread"
    in HTTP handler threads - the PLE int64 gather is the first
    place it bites). The server therefore runs ALL MLX work (model
    load + every generation) in one dedicated worker thread: when a
    factory is supplied, the worker builds the engine from it and
    generate_tokens() funnels jobs to the worker through a queue.
    Without a factory (direct in-process use), generation runs in
    the calling thread as before.
    """

    def __init__(
        self,
        engine: Optional[Engine],
        spec: str = "auto",
        drafter: Optional[DFlash2Drafter] = None,
        head: Optional[MTPHead] = None,
        block_size: int = 8,
        factory=None,
        model_id: Optional[str] = None,
    ):
        self.spec = spec
        self.block_size = block_size
        self.factory = factory
        self.lock = threading.Lock()
        self._jobs: "queue.Queue" = queue.Queue()
        self._ready = threading.Event()
        self._build_error: Optional[BaseException] = None
        self._worker: Optional[threading.Thread] = None
        self.engine: Optional[Engine] = None
        self.dflash = None
        self.mtp = None
        self.auto = None
        if factory is None:
            if engine is None:
                raise ValueError("Backend needs an engine or a factory")
            self._build(engine, drafter, head)
            self.model_id = engine.model_path.name
            self._ready.set()
        else:
            if model_id is None:
                raise ValueError("factory-backed Backend needs model_id")
            self.model_id = model_id

    def _build(self, engine, drafter, head) -> None:
        self.engine = engine
        self.dflash = (
            DFlashGenerator(engine, drafter, block_size=self.block_size)
            if drafter
            else None
        )
        self.mtp = MTPGenerator(engine, head) if head else None
        self.auto = (
            AutoGenerator(engine, head)
            if (self.spec == "auto" and head is not None)
            else None
        )

    def start(self) -> None:
        """Spawn the worker thread (factory mode only; idempotent)."""
        if self.factory is None or self._worker is not None:
            return
        self._worker = threading.Thread(
            target=self._worker_loop, name="qwen4mac-mlx-worker", daemon=True
        )
        self._worker.start()

    def wait_ready(self) -> None:
        if self.factory is None:
            return
        self.start()
        self._ready.wait()
        if self._build_error is not None:
            raise RuntimeError(f"model build failed: {self._build_error}")

    def _worker_loop(self) -> None:
        try:
            engine, drafter, head = self.factory()
            self._build(engine, drafter, head)
        except BaseException as exc:  # noqa: BLE001
            self._build_error = exc
        self._ready.set()
        if self._build_error is not None:
            return
        while True:
            job = self._jobs.get()
            fn, box, done = job
            try:
                box["result"] = fn()
            except BaseException as exc:  # noqa: BLE001
                box["error"] = exc
            done.set()

    def generate_tokens(
        self,
        prompt_ids: List[int],
        max_tokens: int,
        params: SamplingParams,
        on_token=None,
    ) -> tuple[List[int], dict]:
        if self.factory is None:
            return self._generate_tokens_impl(prompt_ids, max_tokens, params, on_token)
        self.wait_ready()
        box: dict = {}
        done = threading.Event()
        self._jobs.put(
            (
                lambda: self._generate_tokens_impl(
                    prompt_ids, max_tokens, params, on_token
                ),
                box,
                done,
            )
        )
        done.wait()
        if "error" in box:
            raise box["error"]
        return box["result"]

    def _generate_tokens_impl(
        self,
        prompt_ids: List[int],
        max_tokens: int,
        params: SamplingParams,
        on_token=None,
    ) -> tuple[List[int], dict]:
        t0 = time.perf_counter()
        first = {}

        def wrapped(tok):
            if "ttft" not in first:
                first["ttft"] = time.perf_counter() - t0
            if on_token is not None:
                on_token(tok)

        if self.spec == "dflash" and self.dflash is not None and params.temperature == 0.0:
            tokens, stats = self.dflash.generate(
                prompt_ids, max_tokens=max_tokens, on_token=wrapped
            )
            info = {"spec": "dflash", "tokens_per_round": stats.tokens_per_round}
        elif self.spec == "auto" and self.auto is not None:
            tokens, stats = self.auto.generate(
                prompt_ids, max_tokens=max_tokens, params=params, on_token=wrapped
            )
            info = {"spec": "auto", "tokens_per_round": stats.tokens_per_round}
        elif self.spec in ("mtp", "auto") and self.mtp is not None:
            tokens, stats = self.mtp.generate(
                prompt_ids, max_tokens=max_tokens, params=params, on_token=wrapped
            )
            info = {"spec": "mtp", "tokens_per_round": stats.tokens_per_round}
        else:
            tokens = []
            for tok in self.engine.generate(
                prompt_ids, max_tokens=max_tokens, params=params
            ):
                tokens.append(tok)
                wrapped(tok)
            info = {"spec": "none"}
        total = time.perf_counter() - t0
        info.update(
            {
                "ttft_s": first.get("ttft", total),
                "total_s": total,
                "completion_tokens": len(tokens),
            }
        )
        return tokens, info


def make_handler(backend: Backend):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # quiet
            pass

        def _send_json(self, payload: dict, status: int = 200):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _error(self, message: str, status: int = 400):
            self._send_json({"error": {"message": message, "type": "invalid_request_error"}}, status)

        def do_GET(self):
            if self.path == "/health":
                self._send_json({"status": "ok", "model": backend.model_id})
            elif self.path == "/v1/models":
                self._send_json(
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": backend.model_id,
                                "object": "model",
                                "created": 0,
                                "owned_by": "qwen4mac",
                            }
                        ],
                    }
                )
            else:
                self._error("not found", 404)

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self._error("not found", 404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                request = json.loads(self.rfile.read(length) or b"{}")
            except Exception as exc:  # noqa: BLE001
                self._error(f"bad request body: {exc}")
                return
            self._chat(request)

        def _chat(self, request: dict):
            backend.wait_ready()
            messages = request.get("messages")
            if not messages:
                self._error("messages is required")
                return
            tokenizer = backend.engine.tokenizer
            template_kwargs = {}
            if request.get("tools"):
                template_kwargs["tools"] = request["tools"]
            if request.get("reasoning_effort"):
                template_kwargs["reasoning_effort"] = request["reasoning_effort"]
            try:
                prompt_ids = as_token_ids(
                    tokenizer.apply_chat_template(
                        messages,
                        add_generation_prompt=True,
                        tokenize=True,
                        **template_kwargs,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                self._error(f"chat template failed: {exc}")
                return
            params = SamplingParams(
                temperature=float(request.get("temperature", 0.0) or 0.0),
                top_p=float(request.get("top_p", 1.0) or 1.0),
                top_k=int(request.get("top_k", 0) or 0),
                repetition_penalty=float(request.get("repetition_penalty", 1.0) or 1.0),
            )
            max_tokens = int(request.get("max_tokens", 512) or 512)
            stream = bool(request.get("stream"))
            chat_id = "chatcmpl-" + uuid.uuid4().hex[:24]
            created = int(time.time())

            if not stream:
                with backend.lock:
                    tokens, info = backend.generate_tokens(
                        prompt_ids, max_tokens, params
                    )
                text = tokenizer.decode(tokens, skip_special_tokens=False)
                reasoning, content = split_reasoning(text)
                message = {"role": "assistant", "content": content}
                if reasoning:
                    message["reasoning_content"] = reasoning
                finish = "stop"
                if request.get("tools"):
                    calls = parse_tool_calls(content)
                    if calls:
                        message["tool_calls"] = calls
                        message["content"] = _TOOL_CALL_RE.sub("", content).strip() or None
                        finish = "tool_calls"
                self._send_json(
                    {
                        "id": chat_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": backend.model_id,
                        "choices": [
                            {"index": 0, "message": message, "finish_reason": finish}
                        ],
                        "usage": {
                            "prompt_tokens": len(prompt_ids),
                            "completion_tokens": len(tokens),
                            "total_tokens": len(prompt_ids) + len(tokens),
                        },
                        "timings": info,
                    }
                )
                return

            # Streaming: emit deltas as tokens land.
            # The SSE body has no Content-Length, so the connection
            # must close at the end of the response or a read-to-EOF
            # client waits forever for a body that already finished.
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            state = {"sent_reasoning": 0, "sent_content": 0, "tokens": []}

            def emit(payload: dict):
                self.wfile.write(b"data: " + json.dumps(payload).encode() + b"\n\n")
                self.wfile.flush()

            def chunk(delta: dict, finish=None):
                emit(
                    {
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": backend.model_id,
                        "choices": [
                            {"index": 0, "delta": delta, "finish_reason": finish}
                        ],
                    }
                )

            chunk({"role": "assistant"})

            def on_token(tok: int):
                state["tokens"].append(tok)
                text = tokenizer.decode(state["tokens"], skip_special_tokens=False)
                reasoning, content = split_reasoning(text)
                delta = {}
                if len(reasoning) > state["sent_reasoning"]:
                    delta["reasoning_content"] = reasoning[state["sent_reasoning"]:]
                    state["sent_reasoning"] = len(reasoning)
                if len(content) > state["sent_content"]:
                    delta["content"] = content[state["sent_content"]:]
                    state["sent_content"] = len(content)
                if delta:
                    chunk(delta)

            with backend.lock:
                tokens, info = backend.generate_tokens(
                    prompt_ids, max_tokens, params, on_token=on_token
                )
            chunk({}, finish="stop")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


def serve(backend: Backend, host: str = "127.0.0.1", port: int = 8004):
    backend.start()
    server = ThreadingHTTPServer((host, port), make_handler(backend))
    print(f"qwen4mac serving {backend.model_id} on http://{host}:{port} (spec={backend.spec})")
    server.serve_forever()

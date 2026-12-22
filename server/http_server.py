#!/usr/bin/env python3
"""OpenAI-compatible multimodal HTTP/SSE frontend for nemochonk_engine (LAN-accessible)."""

from __future__ import annotations

import argparse
import ctypes
import hmac
import json
import os
import select
import signal
import socket
import subprocess
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator

# Prevent CPU thread oversubscription across multiprocess HTTP/tokenizer workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("RAYON_NUM_THREADS", "1")

from tekken_tokenizer import TekkenTokenizer, split_reasoning_and_tools


class ShmImageRingClient:
    """Process-shared 3-slot FP32 POSIX SHM Image Ring client (backed by build/libnc_shm.so)."""

    def __init__(self, sock_path: str) -> None:
        self._lib = None
        self._ring = None
        self._shm_name = b""
        so_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "build", "libnc_shm.so"))
        if not os.path.exists(so_path):
            return
        try:
            lib = ctypes.CDLL(so_path)
            lib.nc_shm_ring_name_from_sock.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
            lib.nc_shm_ring_name_from_sock.restype = None
            lib.nc_shm_ring_open.argtypes = [ctypes.c_char_p]
            lib.nc_shm_ring_open.restype = ctypes.c_void_p
            lib.nc_shm_ring_close.argtypes = [ctypes.c_void_p]
            lib.nc_shm_ring_close.restype = None
            lib.nc_shm_ring_reserve.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.nc_shm_ring_reserve.restype = ctypes.c_int
            lib.nc_shm_ring_write.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_uint32,
            ]
            lib.nc_shm_ring_write.restype = ctypes.c_int
            lib.nc_shm_ring_commit.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.nc_shm_ring_commit.restype = ctypes.c_int
            lib.nc_shm_ring_abort.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.nc_shm_ring_abort.restype = None

            name_buf = ctypes.create_string_buffer(128)
            lib.nc_shm_ring_name_from_sock(sock_path.encode("utf-8"), name_buf, 128)
            self._shm_name = name_buf.value
            self._lib = lib
            self._ring = lib.nc_shm_ring_open(self._shm_name)
        except Exception:
            self._lib = None
            self._ring = None

    def _ensure_open(self) -> bool:
        if self._ring:
            return True
        if self._lib and self._shm_name:
            self._ring = self._lib.nc_shm_ring_open(self._shm_name)
        return bool(self._ring)

    def publish_images(self, images: list[tuple[int, int, bytes]]) -> tuple[list[dict[str, Any]], list[int], list[int]] | None:
        """Atomically publish 1..3 FP32 CHW images into the shared ring; returns (descs, slots, gens) or None."""
        n = len(images)
        if n <= 0 or n > 3 or not self._ensure_open():
            return None
        c_slots = (ctypes.c_int * 3)()
        c_gens = (ctypes.c_uint64 * 3)()
        reserved = False
        for _ in range(10):
            if self._lib.nc_shm_ring_reserve(self._ring, n, c_slots, c_gens) == 0:
                reserved = True
                break
            time.sleep(0.002)
        if not reserved:
            return None

        slots = [int(c_slots[i]) for i in range(n)]
        gens = [int(c_gens[i]) for i in range(n)]
        descs: list[dict[str, Any]] = []
        for i, (h, w, raw_f32) in enumerate(images):
            buf = ctypes.c_char_p(raw_f32)
            rc = self._lib.nc_shm_ring_write(
                self._ring, slots[i], gens[i], int(h), int(w), ctypes.cast(buf, ctypes.c_void_p), len(raw_f32)
            )
            if rc != 0:
                self._lib.nc_shm_ring_abort(self._ring, n, c_slots, c_gens)
                return None
            descs.append({"height": h, "width": w, "shm_slot": slots[i], "shm_gen": gens[i]})

        if self._lib.nc_shm_ring_commit(self._ring, n, c_slots, c_gens) != 0:
            self._lib.nc_shm_ring_abort(self._ring, n, c_slots, c_gens)
            return None
        return descs, slots, gens

    def abort(self, slots: list[int], gens: list[int]) -> None:
        if not slots or not self._ring or not self._lib:
            return
        n = len(slots)
        c_slots = (ctypes.c_int * 3)()
        c_gens = (ctypes.c_uint64 * 3)()
        for i in range(n):
            c_slots[i] = slots[i]
            c_gens[i] = gens[i]
        self._lib.nc_shm_ring_abort(self._ring, n, c_slots, c_gens)


class ReusePortThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 256

    def __init__(self, server_address, RequestHandlerClass, reuse_port: bool = False):
        self._reuse_port = reuse_port
        super().__init__(server_address, RequestHandlerClass)

    def server_bind(self) -> None:
        if self._reuse_port and hasattr(socket, "SO_REUSEPORT"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        super().server_bind()


def _extract_prediction_text(pred: Any) -> str:
    if isinstance(pred, str):
        return pred
    if isinstance(pred, dict):
        c = pred.get("content", "")
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            parts = []
            for item in c:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            return "".join(parts)
    return ""


class EngineClient:
    def __init__(self, sock_path: str) -> None:
        self.sock_path = sock_path

    def health(self) -> dict[str, Any]:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(5.0)
            s.connect(self.sock_path)
            s.sendall(b'{"health":true}\n')
            data = s.recv(8192).decode("utf-8")
            return json.loads(data.strip())

    def stream_tokens(self, payload: dict[str, Any], keepalive_s: float = 0.0) -> Iterator[dict[str, Any]]:
        ipc_timeout = float(os.environ.get("NC_IPC_TIMEOUT", "600"))
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            if keepalive_s <= 0.0 and ipc_timeout > 0.0:
                s.settimeout(ipc_timeout)
            s.connect(self.sock_path)
            s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            buf = b""
            while True:
                if keepalive_s > 0.0:
                    r, _, _ = select.select([s], [], [], keepalive_s)
                    if not r:
                        yield {"keepalive": True}
                        continue
                chunk = s.recv(16384)
                if not chunk:
                    break
                buf += chunk
                batch_events: list[dict[str, Any]] = []
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if line:
                        batch_events.append(json.loads(line.decode("utf-8")))
                for bi, ev in enumerate(batch_events):
                    if bi == len(batch_events) - 1:
                        ev["_flush"] = True
                    yield ev


def _format_prometheus_metrics(h: dict[str, Any], model_name: str) -> str:
    max_slots = max(1, int(h.get("max_slots", 1)))
    max_seq = max(1, int(h.get("max_seq_len", 1048576)))
    active = int(h.get("active_sessions", 0))
    pending = int(h.get("pending_requests", 0))
    kv_used = int(h.get("kv_used_tokens", 0))
    kv_cap = max(1, int(h.get("kv_capacity_tokens", max_slots * max_seq)))
    kv_ratio = min(1.0, max(0.0, kv_used / float(kv_cap)))
    p_tok = int(h.get("prompt_tokens_total", 0))
    c_tok = int(h.get("cached_tokens_total", 0))
    g_tok = int(h.get("generation_tokens_total", 0))
    hits = int(h.get("prefix_cache_hits", 0))
    queries = int(h.get("prefix_cache_queries", 0))
    mtp_d = int(h.get("mtp_drafted_total", 0))
    mtp_a = int(h.get("mtp_accepted_total", 0))
    copy_a = int(h.get("copy_draft_accepted_total", 0))
    lbl = f'model_name="{model_name}"'
    lines = [
        "# HELP nemochonk_up Engine health status (1=up).",
        "# TYPE nemochonk_up gauge",
        "nemochonk_up 1",
        "# HELP vllm:num_requests_running Number of active concurrent requests.",
        "# TYPE vllm:num_requests_running gauge",
        f"vllm:num_requests_running{{{lbl}}} {active}",
        "# HELP vllm:num_requests_waiting Number of queued requests.",
        "# TYPE vllm:num_requests_waiting gauge",
        f"vllm:num_requests_waiting{{{lbl}}} {pending}",
        "# HELP vllm:gpu_cache_usage_perc Fraction of KV/SSM slot capacity in use.",
        "# TYPE vllm:gpu_cache_usage_perc gauge",
        f"vllm:gpu_cache_usage_perc{{{lbl}}} {kv_ratio:.6f}",
        "# HELP vllm:prompt_tokens_total Cumulative prompt tokens processed.",
        "# TYPE vllm:prompt_tokens_total counter",
        f"vllm:prompt_tokens_total{{{lbl}}} {p_tok}",
        "# HELP vllm:generation_tokens_total Cumulative generated tokens emitted.",
        "# TYPE vllm:generation_tokens_total counter",
        f"vllm:generation_tokens_total{{{lbl}}} {g_tok}",
        "# HELP vllm:prefix_cache_hits_total Prefix cache hit count.",
        "# TYPE vllm:prefix_cache_hits_total counter",
        f"vllm:prefix_cache_hits_total{{{lbl}}} {hits}",
        "# HELP vllm:prefix_cache_queries_total Prefix cache query count.",
        "# TYPE vllm:prefix_cache_queries_total counter",
        f"vllm:prefix_cache_queries_total{{{lbl}}} {queries}",
        "# HELP nemochonk_prompt_tokens_cached_total Cumulative prompt tokens served from hybrid prefix cache.",
        "# TYPE nemochonk_prompt_tokens_cached_total counter",
        f"nemochonk_prompt_tokens_cached_total{{{lbl}}} {c_tok}",
        "# HELP nemochonk_mtp_drafted_total Cumulative MTP speculative tokens drafted.",
        "# TYPE nemochonk_mtp_drafted_total counter",
        f"nemochonk_mtp_drafted_total{{{lbl}}} {mtp_d}",
        "# HELP nemochonk_mtp_accepted_total Cumulative MTP speculative tokens accepted.",
        "# TYPE nemochonk_mtp_accepted_total counter",
        f"nemochonk_mtp_accepted_total{{{lbl}}} {mtp_a}",
        "# HELP nemochonk_copy_draft_accepted_total Cumulative zero-cost copy-draft tokens accepted.",
        "# TYPE nemochonk_copy_draft_accepted_total counter",
        f"nemochonk_copy_draft_accepted_total{{{lbl}}} {copy_a}",
        "# HELP nemochonk_max_model_len Maximum context length per slot.",
        "# TYPE nemochonk_max_model_len gauge",
        f"nemochonk_max_model_len{{{lbl}}} {max_seq}",
        "# HELP nemochonk_max_slots Maximum concurrent slots.",
        "# TYPE nemochonk_max_slots gauge",
        f"nemochonk_max_slots{{{lbl}}} {max_slots}",
    ]
    return "\n".join(lines) + "\n"


def make_handler(
    client: EngineClient,
    tokenizer: TekkenTokenizer,
    model_name: str,
    shm_ring: ShmImageRingClient | None = None,
):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def _cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self._cors_headers()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_text(self, code: int, text: str, content_type: str = "text/plain; version=0.0.4; charset=utf-8") -> None:
            body = text.encode("utf-8")
            self.send_response(code)
            self._cors_headers()
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _check_auth(self) -> bool:
            # Keyless 0.0.0.0:8888 by default; set API_KEY or NC_API_KEY to opt in to Bearer auth.
            expected = os.environ.get("API_KEY") or os.environ.get("NC_API_KEY") or ""
            if not expected:
                return True
            hdr = self.headers.get("Authorization", "")
            if hdr.startswith("Bearer ") and hmac.compare_digest(hdr[7:], expected):
                return True
            self._send_json(401, {"error": "unauthorized"})
            return False

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                try:
                    self._send_json(200, client.health())
                except Exception as exc:
                    self._send_json(503, {"status": "unavailable", "error": str(exc)})
            elif path == "/metrics":
                try:
                    h = client.health()
                    self._send_text(200, _format_prometheus_metrics(h, model_name))
                except Exception as exc:
                    self._send_text(503, f"# nemochonk_up 0 ({exc})\nnemochonk_up 0\n")
            elif path == "/props":
                try:
                    h = client.health()
                except Exception:
                    h = {}
                max_seq = int(h.get("max_seq_len", 1048576))
                self._send_json(
                    200,
                    {
                        "default_generation_settings": {
                            "n_ctx": max_seq,
                            "model": model_name,
                        },
                        "total_slots": int(h.get("max_slots", 4)),
                        "model_path": model_name,
                        "modalities": {"vision": bool(h.get("vision", True)), "audio": False},
                    },
                )
            elif path == "/v1/models":
                if not self._check_auth():
                    return
                max_seq = 1048576
                try:
                    max_seq = int(client.health().get("max_seq_len", 1048576))
                except Exception:
                    pass
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": model_name,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "mistralai",
                                "max_model_len": max_seq,
                            }
                        ],
                    },
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path.startswith("/v1/") and not self._check_auth():
                return
            max_body = int(os.environ.get("NC_MAX_BODY_BYTES", str(64 * 1024 * 1024)))
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "invalid Content-Length"})
                return
            if length < 0:
                self._send_json(400, {"error": "negative Content-Length"})
                return
            if length > max_body:
                self._send_json(413, {"error": f"request body too large (max {max_body} bytes)"})
                return
            try:
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"invalid JSON: {exc}"})
                return
            if not isinstance(body, dict):
                self._send_json(400, {"error": "JSON body must be an object"})
                return

            if path == "/v1/chat/completions":
                self._handle_chat(body)
            elif path == "/v1/completions":
                self._handle_completion(body)
            else:
                self._send_json(404, {"error": "not found"})

        def _handle_chat(self, body: dict[str, Any]) -> None:
            messages = body.get("messages", [])
            effort = body.get("reasoning_effort", "high")
            tools = body.get("tools")

            tmp_img_paths: list[str] = []
            shm_slots: list[int] = []
            shm_gens: list[int] = []
            try:
                prompt_ids, images = tokenizer.encode_chat(messages, reasoning_effort=effort, tools=tools)
                img_descs: list[dict[str, Any]] = []
                if images:
                    shm_pub = shm_ring.publish_images(images) if shm_ring is not None else None
                    if shm_pub is not None:
                        img_descs, shm_slots, shm_gens = shm_pub
                    else:
                        for idx, (h, w, raw_f32) in enumerate(images):
                            fpath = f"/dev/shm/nc_img_{uuid.uuid4().hex}_{idx}.f32"
                            with open(fpath, "wb") as f:
                                f.write(raw_f32)
                            tmp_img_paths.append(fpath)
                            img_descs.append({"height": h, "width": w, "path": fpath})

                max_toks = body.get("max_tokens")
                if max_toks is None:
                    max_toks = body.get("max_completion_tokens", 2048)
                req: dict[str, Any] = {
                    "prompt_ids": prompt_ids,
                    "temperature": float(body.get("temperature", 1.0)),
                    "top_p": float(body.get("top_p", 1.0)),
                    "min_p": float(body.get("min_p", 0.005)),
                    "max_tokens": int(max_toks),
                    "seed": int(body.get("seed", int(time.time() * 1000) & 0xFFFFFFFF)),
                    "stop_ids": [tokenizer.eos_id],
                }
                if img_descs:
                    req["images"] = img_descs
                pred_text = _extract_prediction_text(body.get("prediction"))
                if pred_text:
                    req["prediction_ids"] = tokenizer.encode_text(pred_text)

                req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
                created = int(time.time())

                if body.get("stream", False):
                    self.send_response(200)
                    self._cors_headers()
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    in_think = False
                    in_tool_calls = False
                    tool_buf = ""
                    utf8_pending: list[int] = []
                    sse_buf = bytearray()
                    for ev in client.stream_tokens(req, keepalive_s=5.0):
                        if ev.get("keepalive"):
                            try:
                                self.wfile.write(b": keepalive\n\n")
                                self.wfile.flush()
                            except OSError:
                                break
                            continue
                        if "token" in ev:
                            tok = int(ev["token"])
                            if tok == tokenizer.eos_id:
                                continue
                            if utf8_pending:
                                utf8_pending.append(tok)
                                piece = tokenizer.decode_ids(utf8_pending, skip_special=False)
                                if "\ufffd" in piece and len(utf8_pending) < 4:
                                    continue
                                utf8_pending.clear()
                            else:
                                piece = tokenizer.decode_ids([tok], skip_special=False)
                                if "\ufffd" in piece:
                                    utf8_pending.append(tok)
                                    continue
                            if piece == "[THINK]":
                                in_think = True
                                continue
                            if piece == "[/THINK]":
                                in_think = False
                                continue
                            if piece == "[TOOL_CALLS]":
                                if not in_tool_calls:
                                    in_tool_calls = True
                                    tool_buf = "[TOOL_CALLS]"
                                else:
                                    tool_buf += "[TOOL_CALLS]"
                                continue
                            if in_tool_calls:
                                tool_buf += piece
                                continue
                            delta = {"reasoning": piece} if in_think else {"content": piece}
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                            }
                            sse_buf += f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
                            if ev.get("_flush"):
                                try:
                                    self.wfile.write(sse_buf)
                                    self.wfile.flush()
                                except OSError:
                                    break
                                sse_buf.clear()
                        elif ev.get("done"):
                            if utf8_pending:
                                leftover = tokenizer.decode_ids(utf8_pending, skip_special=False)
                                utf8_pending.clear()
                                if leftover and not in_tool_calls:
                                    delta = {"reasoning": leftover} if in_think else {"content": leftover}
                                    rem_chunk = {
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_name,
                                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                    }
                                    sse_buf += f"data: {json.dumps(rem_chunk)}\n\n".encode("utf-8")
                            if sse_buf:
                                self.wfile.write(sse_buf)
                                sse_buf.clear()
                            finish_reason = "stop"
                            if in_tool_calls and tool_buf:
                                _, leftover_content, parsed_tools = split_reasoning_and_tools(tool_buf)
                                if parsed_tools:
                                    finish_reason = "tool_calls"
                                    tc_deltas = []
                                    for ti, tc in enumerate(parsed_tools):
                                        tc_deltas.append({"index": ti, **tc})
                                    tc_chunk = {
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_name,
                                        "choices": [
                                            {"index": 0, "delta": {"tool_calls": tc_deltas}, "finish_reason": None}
                                        ],
                                    }
                                    self.wfile.write(f"data: {json.dumps(tc_chunk)}\n\n".encode("utf-8"))
                                elif leftover_content:
                                    fb_chunk = {
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_name,
                                        "choices": [
                                            {"index": 0, "delta": {"content": leftover_content}, "finish_reason": None}
                                        ],
                                    }
                                    self.wfile.write(f"data: {json.dumps(fb_chunk)}\n\n".encode("utf-8"))

                            p_toks = ev.get("prompt_tokens", len(prompt_ids))
                            c_toks = ev.get("cached_tokens", 0)
                            g_toks = ev.get("generated_tokens", 0)
                            end_chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                                "usage": {
                                    "prompt_tokens": p_toks,
                                    "completion_tokens": g_toks,
                                    "total_tokens": p_toks + g_toks,
                                    "prompt_tokens_details": {"cached_tokens": c_toks},
                                },
                            }
                            self.wfile.write(f"data: {json.dumps(end_chunk)}\n\n".encode("utf-8"))
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                    return

                gen_ids: list[int] = []
                stats: dict[str, Any] = {}
                for ev in client.stream_tokens(req):
                    if "token" in ev:
                        tok = int(ev["token"])
                        if tok != tokenizer.eos_id:
                            gen_ids.append(tok)
                    elif ev.get("done"):
                        stats = ev

                text = tokenizer.decode_ids(gen_ids, skip_special=False)
                reasoning, content, tool_calls = split_reasoning_and_tools(text)
                msg: dict[str, Any] = {"role": "assistant", "content": content}
                if reasoning is not None:
                    msg["reasoning"] = reasoning
                if tool_calls:
                    msg["tool_calls"] = tool_calls

                p_toks = stats.get("prompt_tokens", len(prompt_ids))
                c_toks = stats.get("cached_tokens", 0)
                g_toks = stats.get("generated_tokens", len(gen_ids))
                self._send_json(
                    200,
                    {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": msg,
                                "finish_reason": "tool_calls" if tool_calls else "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": p_toks,
                            "completion_tokens": g_toks,
                            "total_tokens": p_toks + g_toks,
                            "prompt_tokens_details": {"cached_tokens": c_toks},
                        },
                        "nemochonk_metrics": {
                            "prefill_tok_s": stats.get("prefill_tok_s", 0.0),
                            "decode_tok_s": stats.get("decode_tok_s", 0.0),
                            "mtp_accept_pct": stats.get("mtp_accept_pct", 0.0),
                            "mtp_cycles": stats.get("mtp_cycles", 0),
                            "mtp_drafted": stats.get("mtp_drafted", 0),
                            "mtp_accepted": stats.get("mtp_accepted", 0),
                            "cached_tokens": c_toks,
                            "copy_draft_accepted": stats.get("copy_draft_accepted", 0),
                            "prefill_ms": stats.get("prefill_ms", 0.0),
                            "decode_ms": stats.get("decode_ms", 0.0),
                        },
                    },
                )
            except Exception as exc:
                import traceback
                traceback.print_exc()
                self._send_json(500, {"error": str(exc)})
            finally:
                if shm_slots and shm_ring is not None:
                    shm_ring.abort(shm_slots, shm_gens)
                for p in tmp_img_paths:
                    try:
                        os.unlink(p)
                    except OSError:
                        pass

        def _handle_completion(self, body: dict[str, Any]) -> None:
            try:
                prompt = body.get("prompt", "")
                if not isinstance(prompt, str):
                    self._send_json(400, {"error": "prompt must be a string"})
                    return
                prompt_ids = [tokenizer.bos_id] + tokenizer.encode_text(prompt)
                req = {
                    "prompt_ids": prompt_ids,
                    "temperature": float(body.get("temperature", 1.0)),
                    "top_p": float(body.get("top_p", 1.0)),
                    "min_p": float(body.get("min_p", 0.005)),
                    "max_tokens": int(body.get("max_tokens", 256)),
                    "seed": int(body.get("seed", 42)),
                    "stop_ids": [tokenizer.eos_id],
                }
                gen_ids: list[int] = []
                stats: dict[str, Any] = {}
                for ev in client.stream_tokens(req):
                    if "token" in ev:
                        tok = int(ev["token"])
                        if tok != tokenizer.eos_id:
                            gen_ids.append(tok)
                    elif ev.get("done"):
                        stats = ev
                text = tokenizer.decode_ids(gen_ids, skip_special=True)
                self._send_json(
                    200,
                    {
                        "id": f"cmpl-{uuid.uuid4().hex[:16]}",
                        "object": "text_completion",
                        "created": int(time.time()),
                        "model": model_name,
                        "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": stats.get("prompt_tokens", len(prompt_ids)),
                            "completion_tokens": stats.get("generated_tokens", len(gen_ids)),
                            "total_tokens": stats.get("prompt_tokens", len(prompt_ids))
                            + stats.get("generated_tokens", len(gen_ids)),
                        },
                    },
                )
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return Handler


def _run_multiprocess_master(args: argparse.Namespace) -> None:
    workers = max(1, int(args.workers))
    base_cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--socket", args.socket,
        "--model-dir", args.model_dir,
        "--model-name", args.model_name,
        "--host", args.host,
        "--port", str(args.port),
        "--workers", "1",
        "--reuse-port",
    ]
    procs: list[subprocess.Popen] = []
    stopping = False

    def _handle_stop(signum, _frame) -> None:
        nonlocal stopping
        stopping = True
        for p in procs:
            if p.poll() is None:
                try:
                    p.terminate()
                except OSError:
                    pass

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    print(
        f"[http-master] Launching {workers} independent SO_REUSEPORT HTTP/tokenizer workers "
        f"on http://{args.host}:{args.port} (OMP/OPENBLAS/RAYON_NUM_THREADS=1)",
        flush=True,
    )
    for wid in range(workers):
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["RAYON_NUM_THREADS"] = "1"
        env["NC_HTTP_WORKER_ID"] = str(wid)
        procs.append(subprocess.Popen(base_cmd, env=env))

    try:
        while not stopping:
            for i, p in enumerate(procs):
                rc = p.poll()
                if rc is not None and not stopping:
                    print(f"[http-master] Worker {i} (pid={p.pid}) exited rc={rc}; respawning...", flush=True)
                    env = os.environ.copy()
                    env["OMP_NUM_THREADS"] = "1"
                    env["OPENBLAS_NUM_THREADS"] = "1"
                    env["RAYON_NUM_THREADS"] = "1"
                    env["NC_HTTP_WORKER_ID"] = str(i)
                    procs[i] = subprocess.Popen(base_cmd, env=env)
            time.sleep(0.2)
    finally:
        for p in procs:
            if p.poll() is None:
                try:
                    p.terminate()
                except OSError:
                    pass
        deadline = time.time() + 5.0
        for p in procs:
            rem = max(0.0, deadline - time.time())
            try:
                p.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                p.kill()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True, help="Unix socket path of nemochonk_engine")
    ap.add_argument("--model-dir", required=True, help="Model directory containing tekken.json")
    ap.add_argument("--model-name", default="NemoChonk-Nano")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8888)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("HTTP_WORKERS", "4")))
    ap.add_argument("--reuse-port", action="store_true", help="Enable SO_REUSEPORT (used by multiprocess workers)")
    args = ap.parse_args()

    if args.workers > 1:
        _run_multiprocess_master(args)
        return

    tok = TekkenTokenizer(args.model_dir)
    client = EngineClient(args.socket)
    shm_ring = ShmImageRingClient(args.socket)
    wid = os.environ.get("NC_HTTP_WORKER_ID", "0")
    server = ReusePortThreadingHTTPServer(
        (args.host, args.port),
        make_handler(client, tok, args.model_name, shm_ring),
        reuse_port=args.reuse_port,
    )
    print(
        f"[http-w{wid}] OpenAI-compatible multimodal server listening on http://{args.host}:{args.port} "
        f"(reuse_port={args.reuse_port}, shm_ring={'on' if shm_ring._ring else 'fallback'})",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()

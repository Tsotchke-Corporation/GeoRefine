"""One-command OpenAI-compatible server CLI (`georefine-serve`) for Selenite-Facet models.

Automatically detects and serves BOTH:
  - `.glcu` (`GLC-UNI1`) archives (e.g., `Selenite-Qwen3.8-27B-Facet`)
  - `safetensors + BW16-Pack6 + 0-GiB mmap PLE` repos (e.g., `Selenite-Qwen4-35B-A3B-Facet`)

Usage:
    georefine-serve --model Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Facet --port 8000
    georefine-serve --model /path/to/Selenite-Qwen3.8-27B-Facet --cpu-embed --lm-head-quant q8 --scales-f16
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from georefine_runtime.qwen4_facet_torch import (
    detect_facet_repo_format,
    load_facet_model,
)


class FacetGenerationEngine:
    """Thin generation wrapper around a loaded Selenite-Facet PyTorch model + tokenizer."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        model_id: str,
        repo_format: str,
        receipt: Mapping[str, Any] | None = None,
        device: torch.device | str = "cpu",
        default_max_new_tokens: int = 512,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_id = str(model_id)
        self.repo_format = str(repo_format)
        self.receipt = dict(receipt or {})
        self.device = torch.device(device)
        self.default_max_new_tokens = int(default_max_new_tokens)

    def format_chat(self, messages: Sequence[Mapping[str, Any]]) -> str:
        apply_tpl = getattr(self.tokenizer, "apply_chat_template", None)
        if callable(apply_tpl):
            try:
                return str(apply_tpl(list(messages), tokenize=False, add_generation_prompt=True))
            except Exception:
                pass
        lines = []
        for m in messages:
            role = str(m.get("role", "user"))
            content = str(m.get("content", ""))
            lines.append(f"{role}: {content}")
        lines.append("assistant:")
        return "\n".join(lines)

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> dict[str, Any]:
        max_new = int(max_tokens) if max_tokens is not None else self.default_max_new_tokens
        enc = self.tokenizer(prompt, return_tensors="pt")
        input_ids = enc["input_ids"].to(self.device)
        prompt_tokens = int(input_ids.shape[-1])
        gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new}
        if temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)
        else:
            gen_kwargs["do_sample"] = False

        with torch.inference_mode():
            out_ids = self.model.generate(input_ids, **gen_kwargs)

        new_ids = out_ids[0, prompt_tokens:]
        completion_tokens = int(new_ids.shape[-1])
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        return {
            "text": text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "finish_reason": "length" if completion_tokens >= max_new else "stop",
        }


def build_openai_http_server(
    engine: FacetGenerationEngine,
    *,
    host: str = "0.0.0.0",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Create a stdlib `ThreadingHTTPServer` serving OpenAI-compatible endpoints."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/health", "/healthz"):
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": engine.model_id,
                        "format": engine.repo_format,
                        "device": str(engine.device),
                    },
                )
                return
            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": engine.model_id,
                                "object": "model",
                                "owned_by": "tsotchke",
                            }
                        ],
                    },
                )
                return
            self._send_json(404, {"error": {"message": f"Unknown path: {self.path}"}})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}"}})
                return

            max_tokens = req.get("max_tokens")
            temperature = float(req.get("temperature", 0.0))
            top_p = float(req.get("top_p", 1.0))
            now = int(time.time())

            if self.path == "/v1/completions":
                prompt = str(req.get("prompt", ""))
                res = engine.generate(prompt, max_tokens=max_tokens, temperature=temperature, top_p=top_p)
                self._send_json(
                    200,
                    {
                        "id": f"cmpl-{uuid.uuid4().hex[:12]}",
                        "object": "text_completion",
                        "created": now,
                        "model": engine.model_id,
                        "choices": [
                            {
                                "index": 0,
                                "text": res["text"],
                                "finish_reason": res["finish_reason"],
                            }
                        ],
                        "usage": {
                            "prompt_tokens": res["prompt_tokens"],
                            "completion_tokens": res["completion_tokens"],
                            "total_tokens": res["total_tokens"],
                        },
                    },
                )
                return

            if self.path == "/v1/chat/completions":
                messages = req.get("messages") or []
                prompt = engine.format_chat(messages)
                res = engine.generate(prompt, max_tokens=max_tokens, temperature=temperature, top_p=top_p)
                self._send_json(
                    200,
                    {
                        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                        "object": "chat.completion",
                        "created": now,
                        "model": engine.model_id,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": res["text"]},
                                "finish_reason": res["finish_reason"],
                            }
                        ],
                        "usage": {
                            "prompt_tokens": res["prompt_tokens"],
                            "completion_tokens": res["completion_tokens"],
                            "total_tokens": res["total_tokens"],
                        },
                    },
                )
                return

            self._send_json(404, {"error": {"message": f"Unknown path: {self.path}"}})

    return ThreadingHTTPServer((host, int(port)), _Handler)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="georefine-serve",
        description="Serve Selenite-Facet (.glcu or safetensors+BW16-Pack6+PLE) models via an OpenAI-compatible API.",
    )
    p.add_argument("--model", required=True, help="Local model directory or HuggingFace repo ID.")
    p.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0).")
    p.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    p.add_argument("--device", default="auto", help="Target device: auto, cuda, cuda:0, mps, cpu.")
    p.add_argument(
        "--backend",
        choices=("auto", "vllm", "torch"),
        default="auto",
        help="Serving backend: vllm (delegates to `vllm serve`), torch (direct PyTorch server), or auto.",
    )
    p.add_argument("--cpu-embed", action="store_true", help="Offload embed_tokens to CPU RAM (0 GPU VRAM).")
    p.add_argument(
        "--lm-head-quant",
        choices=("none", "q8", "q4"),
        default="none",
        help="Quantize lm_head on-the-fly (q8 or q4, default: none).",
    )
    p.add_argument("--scales-f16", action="store_true", help="Keep BW16 per-group scales in float16.")
    p.add_argument("--max-new-tokens", type=int, default=512, help="Default max_new_tokens per request.")
    p.add_argument("--served-model-name", default=None, help="Model name exposed in /v1/models.")
    p.add_argument("--trust-remote-code", action="store_true", default=True, help="Pass trust_remote_code=True.")
    return p


def _apply_env_flags(args: argparse.Namespace) -> None:
    if args.cpu_embed:
        os.environ["GEOREFINE_FACET_CPU_EMBED"] = "1"
    if args.lm_head_quant and args.lm_head_quant != "none":
        os.environ["GEOREFINE_FACET_LM_HEAD_QUANT"] = args.lm_head_quant
    if args.scales_f16:
        os.environ["GEOREFINE_FACET_SCALES_F16"] = "1"


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _apply_env_flags(args)

    if args.backend == "vllm":
        cmd = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            args.model,
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--load-format",
            "georefine_facet",
            "--trust-remote-code",
        ]
        if args.served_model_name:
            cmd.extend(["--served-model-name", args.served_model_name])
        return int(subprocess.call(cmd))

    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    from transformers import AutoTokenizer

    model, receipt = load_facet_model(
        args.model,
        device=dev,
        trust_remote_code=bool(args.trust_remote_code),
    )
    model_dir = receipt.get("model_dir", args.model)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=bool(args.trust_remote_code))
    repo_fmt = receipt.get("format") or detect_facet_repo_format(model_dir) or "glcu"
    served_name = args.served_model_name or Path(str(args.model)).name
    engine = FacetGenerationEngine(
        model,
        tokenizer,
        model_id=served_name,
        repo_format=str(repo_fmt),
        receipt=receipt,
        device=dev,
        default_max_new_tokens=args.max_new_tokens,
    )
    server = build_openai_http_server(engine, host=args.host, port=args.port)
    print(
        f"[georefine-serve] serving {served_name} ({repo_fmt}) on http://{args.host}:{args.port} "
        f"(device={dev})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


__all__ = [
    "FacetGenerationEngine",
    "build_arg_parser",
    "build_openai_http_server",
    "main",
]

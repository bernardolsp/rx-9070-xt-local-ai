"""Multi-ACP Agent Adapter registry: omp, opencode, and custom ACP servers."""
from __future__ import annotations

import json
import os
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from devbench_pkg.acp_client import ACPClient


@dataclass
class ACPAdapterSpec:
    acp_name: str
    cmd: list[str]
    env: dict[str, str]
    post_session_config: dict[str, str]
    description: str


DEFAULT_REFERENCE_MODEL = "stencil/deepseek/deepseek-v4.1-flash"


def is_hosted_reference(model_id: str, local_provider: str = "radiance") -> bool:
    """True when model_id targets an external reference provider (e.g. stencil/deepseek/...)."""
    if "/" not in model_id:
        return False
    provider = model_id.split("/", 1)[0]
    return provider != local_provider


def read_api_key(key_file: str | None = None) -> str:
    if os.environ.get("LLAMA_SWAP_API_KEY"):
        return os.environ["LLAMA_SWAP_API_KEY"].strip()
    candidates = [
        Path(key_file).expanduser() if key_file else None,
        Path.home() / ".omp" / "agent" / "llama-swap.key",
        Path.home() / ".config" / "local-ai" / "llama-swap.key",
    ]
    for p in candidates:
        if p and p.is_file():
            return p.read_text(encoding="utf-8").strip()
    return ""


def build_adapter(
    *,
    acp: str,
    model_id: str,
    workspace: Path,
    run_dir: Path,
    base_url: str = "http://127.0.0.1:18081/v1",
    api_key: str = "",
    thinking: str = "medium",
    custom_cmd: str = "",
    provider_name: str = "radiance",
) -> ACPAdapterSpec:
    """Create an isolated, zero-cloud-leakage ACP launch specification for a run."""
    run_dir.mkdir(parents=True, exist_ok=True)

    if acp == "omp":
        full_model = model_id if "/" in model_id else f"{provider_name}/{model_id}"
        cfg_path = run_dir / "omp-run-config.yml"
        cfg_text = "\n".join(
            [
                "modelRoles:",
                f"  default: {full_model}",
                f"  task: {full_model}",
                f"  plan: {full_model}",
                f"  slow: {full_model}",
                f"  smol: {full_model}",
                f"  tiny: {full_model}",
                f"  memory: {full_model}",
                f"  advisor: {full_model}",
                f"  judge: {full_model}",
                f"  designer: {full_model}",
                f"  vision: {full_model}",
                f"defaultThinkingLevel: {thinking}",
                "compaction:",
                "  thresholdTokens: 200000",
                "  keepRecentTokens: 32000",
                "  reserveTokens: 24000",
                "task:",
                "  maxConcurrency: 1",
                "",
            ]
        )
        cfg_path.write_text(cfg_text, encoding="utf-8")
        cmd = [
            "omp",
            "--offline",
            "--no-session",
            "--no-lsp",
            "--no-pty",
            "--config",
            str(cfg_path),
            "--model",
            full_model,
            "--thinking",
            thinking,
            "--mode",
            "acp",
        ]
        # Single-GPU local batch=1 engines deadlock and thrash KV cache if parent + task subagent
        # contend for one slot simultaneously; keep every interactive coding + browser tool enabled.
        if not is_hosted_reference(model_id):
            cmd.extend(["--tools", "read,edit,write,bash,grep,glob,eval,wait,todo,ast_edit"])
        return ACPAdapterSpec(
            acp_name="omp",
            cmd=cmd,
            env={},
            post_session_config={},
            description=f"omp --mode=acp ({full_model}, thinking={thinking})",
        )

    if acp == "opencode":
        bare_model = model_id.split("/", 1)[-1]
        oc_cfg = {
            "$schema": "https://opencode.ai/config.json",
            "model": f"radiance/{bare_model}",
            "provider": {
                "radiance": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Local llama-swap",
                    "options": {
                        "baseURL": base_url,
                        "apiKey": api_key or "local",
                    },
                    "models": {
                        bare_model: {
                            "name": bare_model,
                            "limit": {"context": 262144, "output": 16384},
                        }
                    },
                }
            },
        }
        oc_path = run_dir / "opencode-run.json"
        oc_path.write_text(json.dumps(oc_cfg, indent=2), encoding="utf-8")
        cmd = ["opencode", "acp", "--pure", "--cwd", str(workspace)]
        return ACPAdapterSpec(
            acp_name="opencode",
            cmd=cmd,
            env={"OPENCODE_CONFIG": str(oc_path)},
            post_session_config={"model": f"radiance/{bare_model}"},
            description=f"opencode acp --pure (radiance/{bare_model})",
        )

    if acp == "custom":
        if not custom_cmd.strip():
            raise ValueError("--acp custom requires --acp-cmd '<command>'")
        cmd = shlex.split(custom_cmd)
        return ACPAdapterSpec(
            acp_name="custom",
            cmd=cmd,
            env={},
            post_session_config={},
            description=f"custom ACP: {custom_cmd}",
        )

    raise ValueError(f"Unsupported ACP adapter {acp!r}. Use: omp, opencode, custom")


def open_acp_session(
    spec: ACPAdapterSpec,
    workspace: Path,
    wire_log_path: Path,
    init_timeout: float = 45.0,
) -> ACPClient:
    client = ACPClient(cmd=spec.cmd, cwd=workspace, env=spec.env, log_path=wire_log_path)
    client.start()
    client.initialize(timeout=init_timeout)
    client.new_session(workspace, timeout=init_timeout)
    for k, v in spec.post_session_config.items():
        client.set_config_option(k, v)
    return client

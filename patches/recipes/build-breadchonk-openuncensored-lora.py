#!/usr/bin/env python3
"""Build a standard rank-3 PEFT LoRA for Breadchonk (.rad) from OpenUncensored's abliteration_edit.safetensors.

Zero 190 GB BF16 checkpoint download needed: reads the 72 dense i8*bf16[1x128]/fwht128 residual
writers (blocks 8..35: attention.wo, shared_experts.w2, routed_expert_up_proj, ffn.ffn.w2) directly
from the local .rad container via rad-info plane offsets, inverts the unnormalized 128-point
Walsh-Hadamard transform (W = W_rot @ H128 since scale carries /128), and writes:

    lora_B = -B_b * s_b[None, :]   [3072, 3]
    lora_A =  B_b^T @ W            [3, d_in]

matching W' = W - B_b diag(s_b) B_b^T W exactly as a ~4.6 MB PEFT adapter.
"""
import argparse
import json
import mmap
import struct
import subprocess
from pathlib import Path
import numpy as np


def bf16_to_f32(buf: bytes) -> np.ndarray:
    u16 = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32)
    return (u16 << 16).view(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rad", required=True, type=Path, help="Local Breadchonk .rad container")
    ap.add_argument("--edit", required=True, type=Path, help="OpenUncensored abliteration_edit.safetensors")
    ap.add_argument("--params", required=True, type=Path, help="Mistral params.json (for hybrid_layer_pattern)")
    ap.add_argument("--rad-info", required=True, type=Path, help="Path to rad-info binary")
    ap.add_argument("--out", required=True, type=Path, help="Output PEFT adapter directory")
    ap.add_argument("--scale-mult", type=float, default=1.0, help="Optional global multiplier on edit strengths s_b")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    params = json.loads(args.params.read_text())
    pat = params["hybrid_layer_pattern"]
    blocks, b = [], -1
    for c in pat:
        if c in "M*":
            b += 1
        blocks.append(b)

    raw_edit = args.edit.read_bytes()
    hlen = struct.unpack("<Q", raw_edit[:8])[0]
    ehdr = json.loads(raw_edit[8 : 8 + hlen].decode())
    ebase = 8 + hlen

    def get_edit(name: str) -> np.ndarray:
        info = ehdr[name]
        o0, o1 = info["data_offsets"]
        return np.frombuffer(raw_edit[ebase + o0 : ebase + o1], dtype=np.float32).reshape(info["shape"]).astype(np.float64)

    targets = []
    for L, ch in enumerate(pat):
        blk = blocks[L]
        if f"B.{blk}" not in ehdr:
            continue
        if ch == "M":
            targets.append((f"blk.{L}.gdp_out.weight", f"layers.{L}.attention.wo", blk))
        elif ch == "*":
            targets.append((f"blk.{L}.attn_output.weight", f"layers.{L}.attention.wo", blk))
        elif ch == "E":
            j = L - 1  # arch/mistrallarge5/mistrallarge5.cpp:173 shortcut_moe_pos1
            targets.append((f"blk.{j}.ffn_down_shexp.weight", f"layers.{j}.shared_experts.w2", blk))
            targets.append((f"blk.{j}.ffn_latent_out.weight", f"layers.{j}.routed_expert_up_proj", blk))
        elif ch == "-":
            targets.append((f"blk.{L}.ffn_down.weight", f"layers.{L}.ffn.ffn.w2", blk))

    v_out = subprocess.check_output([str(args.rad_info), "-v", str(args.rad)], text=True)
    shapes = {}
    for ln in v_out.splitlines():
        parts = ln.split()
        if len(parts) >= 3 and parts[0].startswith("blk.") and parts[0].endswith(".weight"):
            if "x" in parts[2] and all(x.isdigit() for x in parts[2].split("x")):
                r, c = map(int, parts[2].split("x"))
                shapes[parts[0]] = (r, c, parts[1])

    p_out = subprocess.check_output([str(args.rad_info), "--planes", "blk.*.weight", str(args.rad)], text=True)
    planes: dict[str, list[tuple[int, int]]] = {}
    for ln in p_out.splitlines():
        parts = ln.split()
        if len(parts) >= 3 and parts[0].isdigit() and parts[1].isdigit():
            planes.setdefault(parts[2], []).append((int(parts[0]), int(parts[1])))

    H = np.array([[1.0]], dtype=np.float64)
    for _ in range(7):
        H = np.block([[H, H], [H, -H]])

    tensors = {}
    with open(args.rad, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        for rad_name, ckpt_mod, blk in targets:
            r, c, enc = shapes[rad_name]
            assert r == 3072 and c % 128 == 0 and enc == "i8*bf16[1x128]/fwht128", (rad_name, r, c, enc)
            pl = planes[rad_name]
            codes = np.frombuffer(mm[pl[0][0] : pl[0][0] + pl[0][1]], dtype=np.int8).reshape(r, c).astype(np.float64)
            scales = bf16_to_f32(mm[pl[1][0] : pl[1][0] + pl[1][1]]).reshape(r, c // 128).astype(np.float64)
            W_rot = codes.reshape(r, c // 128, 128) * scales[:, :, None]
            W = (W_rot @ H).reshape(r, c)
            B = get_edit(f"B.{blk}")
            s = get_edit(f"s.{blk}") * args.scale_mult
            tensors[f"base_model.model.{ckpt_mod}.lora_A.weight"] = np.ascontiguousarray((B.T @ W).astype(np.float32))
            tensors[f"base_model.model.{ckpt_mod}.lora_B.weight"] = np.ascontiguousarray((-B * s[None, :]).astype(np.float32))
        mm.close()

    header = {}
    offset = 0
    chunks = []
    for k in sorted(tensors):
        b_arr = tensors[k].tobytes()
        header[k] = {"dtype": "F32", "shape": list(tensors[k].shape), "data_offsets": [offset, offset + len(b_arr)]}
        chunks.append(b_arr)
        offset += len(b_arr)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode()
    out_st = args.out / "adapter_model.safetensors"
    out_st.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks))

    cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "inference_mode": True,
        "base_model_name_or_path": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "r": 3,
        "lora_alpha": 3,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "target_modules": ["attention.wo", "shared_experts.w2", "routed_expert_up_proj", "ffn.ffn.w2"],
    }
    (args.out / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"Wrote {len(tensors)} tensors ({out_st.stat().st_size / 1e6:.2f} MB) to {args.out}")


if __name__ == "__main__":
    main()

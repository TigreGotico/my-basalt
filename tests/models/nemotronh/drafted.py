"""Drafted windows give the greedy text of plain decoding over a tiny pack: with drafts from a list (--spec-oracle) that
is the plain text with wrong tokens in it, so windows keep every count of rows from one to all, and with a tiny DFlash 2
drafter spliced into the pack (convert.py --dflash2).  Rejected rows are taken back from the Mamba-2 states and conv
histories; a window that left them would change the text after it.

    python3 drafted.py BUILD/bin/basalt
"""
from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import numpy as np
    import tiny_gguf
except ImportError as e:
    print(f"skipped: {e}")
    sys.exit(77)

ROOT = Path(__file__).resolve().parents[3]
TOKENS = 96
BLOCK, TARGETS, HEADS, KV, HD, FF, GROUP, RANK, LAYERS = 8, [1, 3, 6], 4, 2, 128, 256, 16, 32, 2


def write_drafter(d: Path) -> None:
    """A DFlash2DraftModel of random BF16 weights at the tiny model's width."""
    E, V, Q, K = tiny_gguf.E, tiny_gguf.V, HEADS * HD, KV * HD
    rng = np.random.default_rng(7)
    shapes = {"fc.weight": (E, len(TARGETS) * E), "hidden_norm.weight": (E,), "norm.weight": (E,),
              "candidate_selector.hidden_projection.weight": (RANK, E),
              "candidate_selector.predecessor_codebook": (V, RANK), "candidate_selector.successor_codebook": (V, RANK)}
    for i in range(LAYERS):
        shapes.update({f"layers.{i}.{n}": s for n, s in (
            ("input_layernorm.weight", (E,)), ("post_attention_layernorm.weight", (E,)), ("self_attn.q_proj.weight", (Q, E)),
            ("self_attn.k_proj.weight", (K, E)), ("self_attn.v_proj.weight", (K, E)), ("self_attn.o_proj.weight", (E, Q)),
            ("self_attn.q_norm.weight", (HD,)), ("self_attn.k_norm.weight", (HD,)), ("mlp.gate_proj.weight", (FF, E)),
            ("mlp.up_proj.weight", (FF, E)), ("mlp.down_proj.weight", (E, FF)), ("attention_conv.base_kernel", (2, 2, E)),
            ("attention_conv.kernel_projection.weight", (4 * E // GROUP, E)), ("mlp_conv.base_kernel", (2, 2, E)),
            ("mlp_conv.kernel_projection.weight", (4 * E // GROUP, E)))})
    head, blob = {}, b""
    for name, shape in shapes.items():
        std = shape[-1] ** -0.5 if len(shape) == 2 else 0.1
        x = (rng.standard_normal(shape) * std + (1.0 if name.endswith("norm.weight") else 0.0)).astype("<f4")
        data = (x.reshape(-1).view("<u4") >> 16).astype("<u2").tobytes()
        head[name] = {"dtype": "BF16", "shape": list(shape), "data_offsets": [len(blob), len(blob) + len(data)]}
        blob += data
    h = json.dumps(head).encode()
    (d / "model.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + blob)
    (d / "README.md").write_text("---\nlicense: apache-2.0\n---\n")
    (d / "config.json").write_text(json.dumps({
        "architectures": ["DFlash2DraftModel"], "hidden_size": E, "vocab_size": V, "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS, "num_key_value_heads": KV, "head_dim": HD, "intermediate_size": FF,
        "sliding_window": 32, "layer_types": ["sliding_attention"] * LAYERS, "is_causal": True, "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_type": "default", "rope_theta": 1e6},
        "dflash_config": {"target_layer_ids": TARGETS, "block_size": BLOCK, "mask_token_id": 5, "conv_group_size": GROUP,
                          "conv_kernel_size": 2, "selector_rank": RANK, "selector_top_k": 4}}))


def main() -> int:
    basalt = sys.argv[1]
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{ROOT}/tools:{ROOT}/tools/convert")
    convert = [sys.executable, str(ROOT / "tools/convert/convert.py")]
    failed = []
    with tempfile.TemporaryDirectory() as d:
        gguf, pack, drafter = Path(d, "m.gguf"), Path(d, "m.basalt"), Path(d, "tiny", "drafter")
        tiny_gguf.build(gguf)
        subprocess.run(convert + ["--gguf", str(gguf), "--out", str(pack)], check=True, env=env, stdout=subprocess.DEVNULL)

        def run(flags: list) -> tuple[list, str]:
            cmd = [basalt, "--model", str(pack), "--tokens", ",".join(str(t * 7 % 97) for t in range(90)), "--max-new",
                   str(TOKENS), "--greedy", *flags]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if r.returncode:
                said = "\n".join(line for line in (r.stdout + r.stderr).splitlines() if "error" in line or "warn" in line)
                sys.exit(f"FAILED: exit {r.returncode}: {' '.join(flags)}\n{said[-2000:]}")
            return [int(m) for m in re.findall(r"^T (\d+)$", r.stdout, re.M)], r.stdout + r.stderr

        plain = run(["--spec", "0"])[0]
        drafter.mkdir(parents=True)
        write_drafter(drafter)
        subprocess.run(convert + ["--dflash2", str(drafter), "--into", str(pack), "--undo-dir", str(Path(d, "undo"))],
                       check=True, env=env, stdout=subprocess.DEVNULL)
        if run(["--spec", "0"])[0] != plain:
            failed.append("plain over the spliced pack")

        def check(name: str, flags: list, want_accepted: bool) -> None:
            got, log = run(flags)
            said = re.search(r"of ([\d.]+) tokens: (\d+) of (\d+) drafts accepted", log)
            first = next((i for i, (a, b) in enumerate(zip(plain, got)) if a != b), None)
            ok = got == plain and said and int(said[3]) > 0 and (int(said[2]) > 0 or not want_accepted)
            print(f"{name}: {len(got)} tokens, {said[0] if said else 'no drafted window'}"
                  + (f", first differs at {first}" if first is not None else "") + ("" if ok else "  FAILED"), flush=True)
            if not ok:
                failed.append(name)

        # the plain text as drafts (generate draws them from the file), wrong at steps that make windows keep 1 .. 8 rows
        wrong = list(plain)
        at = 0
        for keep in (1, 2, 3, 4, 5, 6, 7, 8, 2, 1, 5, 3) * 4:
            at += keep
            if at < len(wrong):
                wrong[at] = (wrong[at] + 1) % tiny_gguf.V
        oracle = Path(d, "oracle.txt")
        oracle.write_text(",".join(map(str, wrong)))
        check("drafts from a list", ["--spec", "8", "--spec-oracle", str(oracle)], True)
        check("the drafter", [], False)
        subprocess.run(convert + ["--roll-back", "--into", str(pack), "--undo-dir", str(Path(d, "undo"))], check=True,
                       env=env, stdout=subprocess.DEVNULL)
        subprocess.run(convert + ["--dflash2", str(drafter), "--into", str(pack), "--undo-dir", str(Path(d, "undo8")),
                                  "--drafter-type", "q8_0"], check=True, env=env, stdout=subprocess.DEVNULL)
        check("the drafter in Q8_0", [], False)
        subprocess.run(convert + ["--roll-back", "--into", str(pack), "--undo-dir", str(Path(d, "undo8"))], check=True,
                       env=env, stdout=subprocess.DEVNULL)
        subprocess.run(convert + ["--dflash2", str(drafter), "--into", str(pack), "--undo-dir", str(Path(d, "undo4")),
                                  "--drafter-type", "nvfp4"], check=True, env=env, stdout=subprocess.DEVNULL)
        check("the drafter in NVFP4", [], False)
    print("FAILED: " + ", ".join(failed) if failed else "PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

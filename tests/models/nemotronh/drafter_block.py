"""One block of the DFlash 2 drafter against a forward written here from its definition (numpy, fp32): the same random
drafter, context rows, block input and head logits.  The engine rounds a product's input rows to BF16, which the bound on
the normed rows allows for.  Then the selector's picks over those rows, and their confidences.

    python3 drafter_block.py BUILD/nemotronh_drafter_block
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import numpy as np
    import drafted
    import tiny_gguf
except ImportError as e:
    print(f"skipped: {e}")
    sys.exit(77)

ROOT = Path(__file__).resolve().parents[3]
CTX, ANCHOR = 40, 7            # as drafter_block.cpp has them
ROWS_BOUND, CONF_BOUND = 1e-2, 0.02


def weights(path: Path) -> dict:
    data = path.read_bytes()
    n = struct.unpack("<Q", data[:8])[0]
    out = {}
    for name, t in json.loads(data[8:8 + n]).items():
        a, b = t["data_offsets"]
        bits = np.frombuffer(data[8 + n + a:8 + n + b], "<u2").astype("<u4") << 16
        out[name] = bits.view("<f4").reshape(t["shape"])
    return out


def block(w: dict, cfg: dict, ctx: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The block's normed rows 1 .. B - 1: ctx [CTX][taps E] is what the drafter reads of the target, x [B][E] its input."""
    eps, theta, window = cfg["rms_norm_eps"], cfg["rope_parameters"]["rope_theta"], cfg["sliding_window"]
    nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    group, b = cfg["dflash_config"]["conv_group_size"], len(x)
    width = x.shape[1]

    def rms(y, weight):
        return y / np.sqrt((y * y).mean(-1, keepdims=True) + eps) * weight

    def rope(y, pos):
        angle = pos[:, None] / theta ** (np.arange(0, hd, 2) / hd)
        angle = np.concatenate((angle, angle), -1)[:, None]
        half = np.concatenate((-y[..., hd // 2:], y[..., :hd // 2]), -1)
        return y * np.cos(angle) + half * np.sin(angle)

    def conv(y, dyn, base):   # two taps over the block's rows, each a per-group factor on top of the base kernel
        out = np.zeros_like(y)
        for tap in range(2):
            factor = base[tap][None] + np.repeat(dyn[:, tap], group, -1)
            out[tap:] += factor[tap:] * y[:len(y) - tap]
        return out

    seen, own = np.arange(len(ctx), dtype=float), np.arange(b, dtype=float) + len(ctx)
    reads = np.concatenate((seen, own))
    mask = (reads[None] <= own[:, None]) & (own[:, None] - reads[None] < window)
    feat = rms(ctx @ w["fc.weight"].T, w["hidden_norm.weight"])
    for i in range(cfg["num_hidden_layers"]):
        def p(name):
            return w[f"layers.{i}.{name}"]

        y = rms(x, p("input_layernorm.weight"))
        dyn = (y @ p("attention_conv.kernel_projection.weight").T).reshape(b, 2, 2, width // group)
        y = conv(y, dyn[:, 0], p("attention_conv.base_kernel")[0])
        q = rope(rms((y @ p("self_attn.q_proj.weight").T).reshape(b, nh, hd), p("self_attn.q_norm.weight")), own)
        keys, values = [], []
        for src, at in ((feat, seen), (y, own)):
            k = (src @ p("self_attn.k_proj.weight").T).reshape(len(src), nkv, hd)
            keys.append(rope(rms(k, p("self_attn.k_norm.weight")), at))
            values.append((src @ p("self_attn.v_proj.weight").T).reshape(len(src), nkv, hd))
        k = np.repeat(np.concatenate(keys), nh // nkv, 1)
        v = np.repeat(np.concatenate(values), nh // nkv, 1)
        score = np.einsum("qhd,khd->hqk", q, k) * hd ** -0.5
        score = np.where(mask[None], score, -np.inf)
        prob = np.exp(score - score.max(-1, keepdims=True))
        prob /= prob.sum(-1, keepdims=True)
        out = np.einsum("hqk,khd->qhd", prob, v).reshape(b, nh * hd) @ p("self_attn.o_proj.weight").T
        x = x + conv(out, dyn[:, 1], p("attention_conv.base_kernel")[1])
        y = rms(x, p("post_attention_layernorm.weight"))
        dyn = (y @ p("mlp_conv.kernel_projection.weight").T).reshape(b, 2, 2, width // group)
        y = conv(y, dyn[:, 0], p("mlp_conv.base_kernel")[0])
        gate = y @ p("mlp.gate_proj.weight").T
        out = (gate / (1 + np.exp(-gate)) * (y @ p("mlp.up_proj.weight").T)) @ p("mlp.down_proj.weight").T
        x = x + conv(out, dyn[:, 1], p("mlp_conv.base_kernel")[1])
    return rms(x[1:], w["norm.weight"])


def picks(w: dict, cfg: dict, rows: np.ndarray, logits: np.ndarray) -> list:
    """Each row's draft among its top-k logits, scored against the draft before it; the anchor stands before the first."""
    gate = rows @ w["candidate_selector.hidden_projection.weight"].T
    before, out = ANCHOR, []
    for t in range(len(rows)):
        cands = np.argsort(-logits[t], kind="stable")[:cfg["dflash_config"]["selector_top_k"]]
        score = logits[t][cands] + (w["candidate_selector.successor_codebook"][cands]
                                    @ (w["candidate_selector.predecessor_codebook"][before] * gate[t]))
        best = int(score.argmax())
        before = int(cands[best])
        share = np.exp(score - score.max())
        out.append((before, float(share[best] / share.sum())))
    return out


def main() -> int:
    program = sys.argv[1]
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{ROOT}/tools:{ROOT}/tools/convert")
    convert = [sys.executable, str(ROOT / "tools/convert/convert.py")]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        gguf, pack, drafter = d / "m.gguf", d / "m.basalt", d / "tiny" / "drafter"
        tiny_gguf.build(gguf)
        subprocess.run(convert + ["--gguf", str(gguf), "--out", str(pack)], check=True, env=env, stdout=subprocess.DEVNULL)
        drafter.mkdir(parents=True)
        drafted.write_drafter(drafter)
        subprocess.run(convert + ["--dflash2", str(drafter), "--into", str(pack), "--undo-dir", str(d / "undo")], check=True,
                       env=env, stdout=subprocess.DEVNULL)
        cfg = json.loads((drafter / "config.json").read_text())
        taps, width = len(cfg["dflash_config"]["target_layer_ids"]), cfg["hidden_size"]
        b = cfg["dflash_config"]["block_size"]
        rng = np.random.default_rng(11)
        # values BF16 holds exactly: the engine's context rows are the reference's
        ctx = (rng.standard_normal((taps, CTX, width)).astype("<f4").view("<u4") >> 16 << 16).view("<f4")
        x = rng.standard_normal((b, width)).astype("<f4")
        logits = (rng.standard_normal((b - 1, cfg["vocab_size"])) * 2).astype("<f4")
        ctx.tofile(d / "ctx.f32")
        x.tofile(d / "x.f32")
        logits.tofile(d / "logits.f32")
        r = subprocess.run([program, str(pack), str(d)], capture_output=True, text=True, timeout=600)
        if r.returncode:
            print((r.stdout + r.stderr)[-2000:])
            return 1
        got = np.fromfile(d / "rows.f32", "<f4").reshape(b - 1, width)
        said = [line.split() for line in (d / "picks.txt").read_text().splitlines()]

        w = weights(drafter / "model.safetensors")
        want = block(w, cfg, np.concatenate(list(ctx), -1).astype(float), x.astype(float))
        rel = float(np.linalg.norm(got - want) / np.linalg.norm(want))
        expected = picks(w, cfg, got.astype(float), logits.astype(float))
        same = [int(i) for i, _ in said] == [i for i, _ in expected]
        conf = max(abs(float(c) - e) for (_, c), (_, e) in zip(said, expected))
        ok = rel < ROWS_BOUND and len(said) == b - 1 and same and conf < CONF_BOUND
        print(f"rows rel {rel:.2e} (bound {ROWS_BOUND:.0e}), picks {'equal' if same else 'differ'}, "
              f"confidence off by {conf:.1e} at most: {'PASSED' if ok else 'FAILED'}")
        if not same:
            print(f"   engine {[int(i) for i, _ in said]}\n   numpy  {[i for i, _ in expected]}")
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

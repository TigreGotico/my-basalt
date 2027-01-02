"""A DFlash 2 block drafter (a DFlash2DraftModel of causal sliding-window layers) for a nemotronh pack that exists:

    python3 tools/convert/convert.py --dflash2 DRAFTER_DIR --into PACK.basalt --undo-dir DIR

appends one section, `dflash2`, and a new meta; no other section moves or changes, and --roll-back undoes it. The
matrices are the release's BF16 bytes, or with --drafter-type q8_0 its Q8_0 blocks (rounded once from the BF16) laid out
as Q8 planes (int8 codes [rows][K], then fp16 scales [rows][K / 32]); with nvfp4, NVFP4 planes (nvfp4_planes.hpp, the
matrix's FP32 scale as `<name>.scale`) rounded once from the BF16, and Q8 planes where a matrix has no whole 128-row
tile.  The selector's codebooks stay BF16 and the vectors are widened to F32. meta.dflash2 records the drafter's shape, its source and licence, and each tensor's type, shape
(fastest axis first) and place in the section. BF16 needs nothing beyond the standard library; the other types need numpy.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from model_file import ModelFile, append_section  # noqa: E402

from checkpoint_inkling2 import DFLASH2_GLOBAL, DFLASH2_LAYER  # noqa: E402  the same drafter, the same names

ALIGN = 256
# what the engine takes (src/models/nemotronh: pack.cpp read_drafter, drafter.cpp Drafter::open, the shared attention)
BLOCK_MAX, HEAD_DIM, GROUP_MAX, RANK_MAX, TOP_K_MAX = 8, 128, 16, 1024, 64
CODEBOOKS = ("selector.pred", "selector.succ")   # the engine reads them by row


def die(msg: str):
    raise SystemExit(f"convert: {msg}")


def header(path: pathlib.Path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def q8_planes(data: bytes, rows: int, cols: int) -> bytes:
    """BF16 [rows][cols] as Q8_0 blocks, the codes first and the scales after them."""
    import numpy as np
    from quant_codecs import q8_0

    x = (np.frombuffer(data, "<u2").astype(np.uint32) << 16).view(np.float32)
    blocks = np.frombuffer(q8_0(x), np.uint8).reshape(rows, cols // 32, 34)
    return blocks[..., 2:].tobytes() + blocks[..., :2].tobytes()


def nvfp4_planes(data: bytes, rows: int, cols: int) -> tuple[bytes, bytes]:
    """BF16 [rows][cols] as NVFP4 planes (codes, then the scale tiles) and the matrix's FP32 scale."""
    import numpy as np
    from checkpoint_experts import nvfp4_quantize
    from checkpoint_museglimmer import scale_tiles

    x = (np.frombuffer(data, "<u2").astype(np.uint32) << 16).view(np.float32).reshape(rows, cols)
    codes, scales, s2 = nvfp4_quantize(x)
    return np.ascontiguousarray(codes).tobytes() + scale_tiles(scales).tobytes(), np.float32(s2).tobytes()


def plan(drafter: pathlib.Path, pack_meta: dict, matrices: str = "bf16"):
    """meta.dflash2 (without offsets' files) and the copies [(file, offset, bytes, section offset)] that fill the section."""
    cfg = json.loads((drafter / "config.json").read_text(encoding="utf-8"))
    dc = cfg.get("dflash_config") or {}
    if cfg.get("architectures") != ["DFlash2DraftModel"]:
        die(f"{drafter}: not a DFlash2DraftModel")
    target = pack_meta["geometry"]
    if int(cfg["hidden_size"]) != int(target["embedding_length"]) or int(cfg["vocab_size"]) != int(target["vocab_size"]):
        die(f"{drafter}: the drafter's width or vocabulary differs from the model's")
    targets = [int(x) for x in dc["target_layer_ids"]]
    if targets != sorted(set(targets)) or targets[0] < 0 or targets[-1] >= int(target["block_count"]):
        die(f"{drafter}: target_layer_ids {targets} are not ascending layers of the model")
    rope = cfg.get("rope_parameters") or {}
    if (cfg.get("is_causal") is not True or cfg.get("attention_bias") or cfg.get("hidden_act", "silu") != "silu"
            or set(cfg.get("layer_types", [])) != {"sliding_attention"} or rope.get("rope_type", "default") != "default"
            or int(dc["conv_kernel_size"]) != 2 or dc.get("final_logit_softcapping") is not None
            or float(dc.get("output_multiplier") or 1.0) != 1.0):
        die(f"{drafter}: a drafter the engine does not run (causal sliding-window layers, SiLU, two-tap convolutions, "
            "plain rope, no softcap or output multiplier)")
    block, heads, kv = int(dc["block_size"]), int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"])
    rank, top_k, group = int(dc["selector_rank"]), int(dc["selector_top_k"]), int(dc["conv_group_size"])
    for ok, what in (
            (2 <= block <= BLOCK_MAX, f"a block of {block} rows; the engine takes 2 to {BLOCK_MAX}"),
            (int(cfg["head_dim"]) == HEAD_DIM, f"heads of {cfg['head_dim']} values; the engine takes {HEAD_DIM}"),
            (kv >= 1 and heads % kv == 0 and heads // kv <= GROUP_MAX,
             f"{heads} query heads over {kv} KV heads; the engine takes whole groups of at most {GROUP_MAX}"),
            (1 <= top_k <= TOP_K_MAX, f"selector_top_k {top_k}; the engine takes 1 to {TOP_K_MAX}"),
            (1 <= rank <= RANK_MAX and rank % 32 == 0, f"selector_rank {rank}; the engine takes multiples of 32 to {RANK_MAX}"),
            (group >= 1 and int(cfg["hidden_size"]) % group == 0, f"conv_group_size {group} does not divide the width"),
            (0 <= int(dc["mask_token_id"]) < int(cfg["vocab_size"]), f"mask_token_id {dc['mask_token_id']} is no token"),
            (int(cfg["num_hidden_layers"]) >= 1 and int(cfg["intermediate_size"]) >= 1 and int(cfg["sliding_window"]) >= 1,
             "no layers, no feed-forward width or no window")):
        if not ok:
            die(f"{drafter}: {what}")
    found, copies, tensors, at = set(), [], {}, 0
    for path in sorted(drafter.glob("*.safetensors")):
        head, base = header(path)
        for key, t in sorted(head.items(), key=lambda kv: kv[0]):
            if key == "__metadata__":
                continue
            m = re.fullmatch(r"layers\.(\d+)\.(.+)", key)
            rule = DFLASH2_LAYER.get(m.group(2)) if m else DFLASH2_GLOBAL.get(key)
            if rule is None or t["dtype"] != "BF16":
                die(f"{path.name}: {key} ({t['dtype']}) is no BF16 drafter tensor the engine knows")
            name = f"blk.{m.group(1)}.{rule[0]}" if m else rule[0]
            found.add(name)
            begin, end = t["data_offsets"]
            at = (at + ALIGN - 1) // ALIGN * ALIGN
            # the vectors the engine reads as fp32 are widened, which is exact
            kind, size = "BF16", end - begin
            if rule[1] == "F32":
                kind, size = "F32", 2 * size
            elif matrices == "nvfp4" and name not in CODEBOOKS and t["shape"][0] % 128 == 0:
                rows, cols = t["shape"]
                if cols % 64:
                    die(f"{path.name}: {key} has rows of {cols}, not whole NVFP4 blocks")
                kind, size = "NVFP4_PLANES", rows * cols // 64 * 36
            elif matrices != "bf16" and name not in CODEBOOKS:
                rows, cols = t["shape"]
                if cols % 32:
                    die(f"{path.name}: {key} has rows of {cols}, not whole Q8_0 blocks")
                kind, size = "Q8_PLANES", rows * cols // 32 * 34
            tensors[name] = {"type": kind, "shape": list(reversed(t["shape"])), "offset": at, "bytes": size}
            copy = (path, base + begin, end - begin, at, kind, t["shape"])
            at += size
            if kind == "NVFP4_PLANES":
                at = (at + ALIGN - 1) // ALIGN * ALIGN
                tensors[name.removesuffix(".weight") + ".scale"] = {"type": "F32", "shape": [1], "offset": at, "bytes": 4}
                copy += (at,)
                at += 4
            copies.append(copy)
    layers = int(cfg["num_hidden_layers"])
    need = {r[0] for r in DFLASH2_GLOBAL.values()} | {f"blk.{i}.{r[0]}" for i in range(layers) for r in DFLASH2_LAYER.values()}
    if need != found:
        die(f"{drafter}: missing {sorted(need - found)[:6]}, extra {sorted(found - need)[:6]}")
    readme = drafter / "README.md"
    licence = re.search(r"^license:\s*(\S+)", readme.read_text(encoding="utf-8"), re.M) if readme.is_file() else None
    record = {
        "source": f"{drafter.resolve().parent.name}/{drafter.resolve().name}",
        "license": licence.group(1) if licence else "see the model card",
        "block_count": layers, "block_size": int(dc["block_size"]), "mask_token_id": int(dc["mask_token_id"]),
        "target_layers": targets, "conv_group": int(dc["conv_group_size"]), "selector_rank": int(dc["selector_rank"]),
        "selector_top_k": int(dc["selector_top_k"]), "sliding_window": int(cfg["sliding_window"]),
        "head_count": int(cfg["num_attention_heads"]), "head_count_kv": int(cfg["num_key_value_heads"]),
        "key_length": int(cfg["head_dim"]), "feed_forward_length": int(cfg["intermediate_size"]),
        "rope_freq_base": float(rope["rope_theta"]), "rms_eps": float(cfg["rms_norm_eps"]), "causal": True,
        "tensors": tensors,
    }
    return record, copies


def add_nemotronh_dflash2(a) -> None:
    pack = pathlib.Path(a.into)
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    record, copies = plan(pathlib.Path(a.dflash2), meta, a.drafter_type or "bf16")
    meta["dflash2"] = record
    blob = pack.with_name(pack.name + ".dflash2.partial")
    try:
        with open(blob, "xb") as out:
            for path, offset, size, at, kind, shape, *scale_at in copies:
                out.write(b"\0" * (at - out.tell()))
                with open(path, "rb") as f:
                    f.seek(offset)
                    data = f.read(size)
                if len(data) != size:
                    die(f"{path.name}: a short read")
                if kind == "F32":   # little endian: a bf16's bytes are the high half of its fp32
                    full = bytearray(2 * size)
                    full[2::4], full[3::4] = data[0::2], data[1::2]
                    data = full
                elif kind == "Q8_PLANES":
                    data = q8_planes(data, *shape)
                elif kind == "NVFP4_PLANES":
                    data, scale = nvfp4_planes(data, *shape)
                out.write(data)
                if scale_at:
                    out.write(b"\0" * (scale_at[0] - out.tell()))
                    out.write(scale)
        append_section(str(pack), "dflash2", str(blob), json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                       a.undo_dir)
    except (ValueError, FileExistsError) as e:
        die(str(e))
    finally:
        if blob.exists():
            os.unlink(blob)
    m = ModelFile(str(pack))
    if not m.verify("dflash2") or not m.verify("meta"):
        die(f"{pack}: the new sections do not read back as written; --roll-back puts the file back")
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(record['tensors'])} drafter tensors from {record['source']}")

# Nemotron 3
<!-- agent-hint
covers: how to pack and run Nemotron 3
source: src/models/nemotronh, tools/convert/checkpoint_nemotronh.py
generated: no
verify: python3 tools/check_docs.py docs/models/nemotron-3.md
see: ../precision/nemotron-3.md
-->

Nemotron 3 is NVIDIA's family of Mamba-2 hybrids with routed experts. This page gives the commands, the layers and
the limits.

```sh
python3 tools/convert/convert.py --checkpoint NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 --out Nemotron-3-Super-120B-A12B-NVFP4.basalt
bin/basalt serve Nemotron-3-Super-120B-A12B-NVFP4.basalt --max-context 32768
```

Architecture id `nemotronh`, file architecture `nemotron_h_moe` (`nemotron_h` for a pack without routed experts).
Nemotron 3 Super 120B-A12B and Nano 30B-A3B, Nemotron 3.5 Lightning 30B-A3B, and the text model of Nemotron 3.5
Super VL (its checkpoint's `language_model.` tensors; the vision encoder is not read). What it supports next to the others: [models](index.md).

## Which file to choose

<!-- files:begin -->
**Short answer:** Take the Cascade 3 NVFP4 file, the only ready one.

| File | Experts (bits per weight) | Other weights | Size | Write, tokens/s | Read, tokens/s | Use it when |
| --- | --- | --- | --- | --- | --- | --- |
| [Nemotron-Labs-Cascade-3-30B-A3B-NVFP4.basalt](https://huggingface.co/ojas-consulting/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4-Basalt) | NVFP4 (4.5) | Q8_0 (8.5) | 20.0 GB | 317 | 14,737 | You want the one ready pack, made by ojas-consulting. Tool calls are unreliable (its maker). The speeds are the mean of two runs without a drafter. |
| Nemotron 3 Super or Nano pack, [built from NVIDIA's release](#pack) | NVFP4 (4.5) | Q8_0 (8.5) / BF16 (16) | not recorded | not measured | not measured | You want another Nemotron 3 model. |
| IQ4_XS GGUF | IQ4_XS (4.25) / IQ4_NL (4.5) | not recorded | not recorded | not measured | not measured | converts, not run |

Measured by us on an RTX 5090 with 96 GB of RAM, in Dolerite (or in Basalt, which it is forked from) unless the cell names another engine. Write and read speeds are for one request.
<!-- files:end -->

**In simple words.** Only Cascade 3 30B has a ready pack. It uses 4 bits for the experts, so each number has 16 steps. For the other Nemotron 3 models you build the file from NVIDIA's release. We measured speed only: treat the quality of the Cascade pack as unknown.

What the file types and bits mean: [choosing a file](../choosing-a-file.md).

## Speed

<!-- nemotron-speed:begin -->
Output tokens per second of the Cascade 3 30B NVFP4 file, on an RTX 5090 at 600 W.

One greedy request of 300 output tokens (temperature 0) after a long prompt, sent twice; the second reply is timed at the client, from its first token to its last. Default settings, 32,768 tokens of context, no other program on the card. The prompts of llama.cpp are one token longer.

| Prompt tokens | Dolerite | llama.cpp, Q8_0 with Q4_0 experts | llama.cpp, Q4_0 |
| ---: | ---: | ---: | ---: |
| 201 | 366 | 373 | 423 |
| 4,060 | 359 | 363 | 409 |
| 15,190 | 343 | 360 | 405 |
| 30,697 | 322 | 351 | 392 |

Measured at: Dolerite, commit `6380caa78` with `--spec 0`; llama.cpp, Q8_0 with Q4_0 experts, commit `7635c1fd4` with `-fa on -ub 2048 -b 2048`; llama.cpp, Q4_0, commit `7635c1fd4` with `-fa on -ub 2048 -b 2048`.

Dolerite with its [DFlash 2 drafter](#drafter) and without it (`--spec 0`), at commit `b8e6ae8ca`. One request of 600 output tokens after a short prompt, at temperature 0.6 with seed 1. Each value is the mean of two requests.

| Text | Plain | With the drafter |
| :--- | ---: | ---: |
| Code | 352 | 446 |
| English prose | 353 | 357 |
| Portuguese prose | 353 | 315 |
<!-- nemotron-speed:end -->

The Write and Read columns of the file table come from another method, given in [Benchmarks](../benchmarks.md). Do not
compare them with the two tables here.

llama.cpp runs without a drafter. Its "Q8_0 with Q4_0 experts" file has the bit widths of the Dolerite file. It is made
from the Q4_0 file, so only its speed means something. Its Q4_0 file has fewer bits.

The drafter gains on code. It gains nothing on English prose and it is slower than plain decoding on Portuguese prose.
`--spec 0` turns it off.

## Layers

Three kinds of layer in the order the checkpoint's `hybrid_override_pattern` (3.5: the `layers_block_type` list, `mamba` or `linear_attention`, `attention` or `full_attention`, `moe`) gives, each `x + mixer(rms_norm(x))`:

- `M`, Mamba-2: `in_proj` into z, xBC and dt; a causal conv of width 4 with SiLU on xBC; the selective scan
  (`dt = softplus(dt + dt_bias)`, `S = exp(dt A) S + dt x B^T`, `y = S C + D x`, groups of heads sharing B and C);
  the gated group norm `w * rms_norm_group(y * silu(z))`; `out_proj`.
- `*`, attention: grouped-query heads of 128 values, no positional encoding, an FP16 KV cache.
- `E`, mixture of experts: a sigmoid router with a correction bias picks the top-k experts, normalized and scaled;
  the experts are relu^2 (`down(relu(up(x))^2)`, no gate) and run on the latent projection of the normed row (Super:
  1,024 wide), their weighted sum projected back; one shared expert beside them on the normed row.
- `-`, a dense relu^2 MLP (the pattern of some releases).

Super: 88 layers (40 M, 40 E, 8 attention), hidden 4,096, 512 experts top-22, latent 1,024, expert width 2,688, shared
expert 5,376, 32 query heads over 2 KV heads, vocab 131,072, 262,144 positions. Nano and 3.5 Lightning: 52 layers,
hidden 2,688, 128 experts top-6, no latent projection, so the experts read the 2,688-wide normed row.

## Pack

Ready pack: [Cascade 3 30B-A3B, NVFP4](https://huggingface.co/ojas-consulting/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4-Basalt), made by ojas-consulting, not by this fork. Its page reports
unreliable tool calls and no quality comparison with the original model: read it before you give the model tools. The
Nemotron Cascade 3 row of [Benchmarks](../benchmarks.md) was measured with this file.

The first command above makes a pack from NVIDIA's NVFP4 checkpoint, or from a BF16 one.

The routed experts keep the checkpoint's NVFP4 codes and scales bit for bit, stored at their width rounded up to
whole 256-value tiles, which the grouped kernels read: zero columns on the up rows and zero rows on the down part
(2,688 is stored as 2,816); the engine pads their input rows with zeros and keeps the first 2,688 outputs. A GGUF
keeps its rows as they are, so a GGUF of a model without the latent projection does not open. A pruned checkpoint
(`num_experts_per_layer`) is padded to `n_routed_experts` per layer with zero experts whose router rows are zero and
whose correction bias no top-k takes, so the engine sees one expert count. The projections are rounded once to
Q8_0, the embedding is BF16, norms, the Mamba-2 constants and the router F32. The MTP block (an attention layer behind
`eh_proj`, then a MoE whose BF16 experts are rounded once to NVFP4) follows the main stack as `blk.88` and `blk.89`
under llama.cpp's next-n names, with `nextn_layer_kinds` in the geometry; `block_count` stays the main stack's. A GGUF of `nemotron_h_moe` converts with `--gguf`, its tensors as they are (an IQ4_XS GGUF: IQ4_XS
up and IQ4_NL down experts, IQ4_XS projections, a Q6_K head). The projections must be a type the decode product
takes (Q8_0, Q6_K, IQ4_NL, IQ4_XS); the load refuses another.

The tokenizer is tekken's split (o200k's case-aware expression, no contractions, one digit a piece), which llama.cpp
names `pixtral`, with merges ignored for a piece that is a vocabulary entry.

### Drafter

`tools/convert/convert.py --dflash2 DRAFTER_DIR --into PACK --undo-dir DIR` adds a DFlash 2 drafter to a pack;
`--roll-back` takes it out. The drafter for Cascade 3 30B-A3B is
[leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2),
trained by leventct, licence openmdw-1.1. The pack keeps its BF16 matrices as released, and records its source and
licence.

## Running

The routed experts live in the expert tier: in RAM, with the copies the card has room for. The dense part, the
caches and the window scratch stay on the main card.

- One card (`--gpu-mode` peer and split are refused) and one slot: the Mamba-2 state and conv history belong to
  one sequence.
- A window is at most 8 tokens. A prompt is read a layer at a time over spans of up to 16,384 tokens through the MMQ
  products: the dense parts in chunks of 1,024 rows (512 where the experts do not all fit beside them), the span's
  picks grouped by expert, and each expert the span routes to copied to the card once per layer and multiplied over all
  of its rows. A rest of fewer than 64 tokens, and every prompt of a pack whose formats have no MMQ product, is read in
  windows through the decode products.
- The default `--vram-reserve-mib` is 3 GiB: the expert arena is sized after the session and the prompt path are on
  the card, and an arena that does not map opens again with 512 MiB more reserve.
- `--spec 2`: the pack's MTP block drafts one token a window. It reads the main model's hidden state after the final
  norm and the embedding of the token after it (`eh_proj` over the embedding, then the hidden state), keeps an
  attention cache of its own over the prompt and the reply, and its experts join the expert tier. A two-row window
  writes its Mamba-2 states aside; when the draft is dropped, the kept row is scanned again from the states before the
  window. Off
  without `--spec`: the block's experts then take no VRAM.
- A pack with a DFlash 2 block drafter drafts in windows of its block, 8 tokens, unless `--spec` says otherwise
  (0 or 1: plain decode). The drafter reads the residual after the layers it was trained on and proposes the next 7
  tokens; the model checks each one, so the drafts change only the speed. Rejected rows are taken back: the window
  writes its Mamba-2 states aside, and the kept rows are scanned again from the states before it.
- The Mamba-2 state only moves forward, so the session keeps no checkpoints: a request that does not continue the
  last one reads its prompt from the start. Parking a conversation and the prompt cache do not apply.
- Temperature, top-k, top-p, min-p, the repetition, presence and frequency penalties, logit bias and grammars work.

## Chat

The server renders the pack's own chat template. Turns are `<|im_start|>` ROLE, closed by `<|im_end|>`; thinking is a
`<think>` block (`enable_thinking`, and `low_effort` as the template's own switch); tools are called as
`<tool_call><function=NAME><parameter=P>` blocks, the form the template instructs. Earlier turns' thinking is
dropped unless the request keeps it (`preserve_reasoning`, the template's `truncate_history_thinking` off).

## Parity

The model's kernels (the conv and its history, the scan, the gated norm, relu^2, the expert sum) and the shared
attention are
checked against double CPU references at Super's geometry by `nemotronh_ops_parity`, the scan also token by token
against a whole window. The relu^2 experts, NVFP4 and IQ4_XS/IQ4_NL, are checked CPU against GPU against a plain
reference by `native_expert_parity_nemotronh`. Quality against a reference: [precision](../precision/nemotron-3.md).

---
[← MiniMax M3.1 Flash](minimax-m3-1-flash.md) · [Home](../index.md) · [Nemotron 3 precision →](../precision/nemotron-3.md)

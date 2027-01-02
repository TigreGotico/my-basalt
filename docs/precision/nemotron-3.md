# Nemotron 3 precision
<!-- agent-hint
covers: where Nemotron 3 rounds
source: src/models/nemotronh
generated: no
verify: python3 tools/check_docs.py docs/precision/nemotron-3.md
see: ../models/step-3-7-flash.md
-->

Where Nemotron 3 rounds. Guide: [Nemotron 3](../models/nemotron-3.md). Method: the [quality suite](quality-suite.md).

## Weights

| Tensors | NVFP4 pack (from NVIDIA's NVFP4 checkpoint) | IQ4_XS pack (from an IQ4_XS GGUF) |
| --- | --- | --- |
| Routed experts | NVFP4: the checkpoint's E2M1 codes and E4M3 block scales bit for bit, its FP32 scale per matrix | IQ4_XS up, IQ4_NL down, as the GGUF |
| Projections (Mamba-2 in/out, q/k/v/o, latent, shared expert) | Q8_0, rounded once from the checkpoint's values | IQ4_XS, as the GGUF |
| Head | Q8_0 | Q6_K |
| Embedding | BF16 | IQ4_XS |
| Norms, Mamba-2 A, D, dt bias, conv, router and its bias | F32 | F32 |

## Stages

- Activations are F32 between kernels. Each projection quantizes its input row to Q8_1 and accumulates in F32
  (the decode product); the experts the same, the CPU pool's rows included.
- The Mamba-2 conv, scan and gated norm run in F32; the scan state is F32 and accumulates over the conversation.
- The attention cache is FP16. The scores are computed on the FP16 tensor cores with FP16 queries, the softmax is taken
  in F32 and the probabilities are rounded to FP16, in a decode window and in a prompt read alike. The relative error of
  the attention output against an FP64 reference is 1.7e-4 to 2.9e-4. The two paths of the shared kernel add the keys in a different order, so a
  long prompt's answer can differ in wording from the answer after the same prompt read token by token. A decode row's
  result does not depend on the width of its window.
- The shared attention kernel takes at most 32 query heads, a power of 2 (up to 16) for each KV head. A pack with other
  head counts uses the model's own kernel for decode windows and prompt reads: scores, softmax and output in F32 over
  the FP16 cache.
- The expert sum adds the experts' rows in F32 in a fixed order.
- Experts stored past their width (to whole 256-value tiles) hold zeros there and read zero inputs: no value moves.
- A prompt span's products (the projections and the experts) run on MMQ: the activations are rounded to q8_1 and
  the products accumulate on int8 tensor cores; the NVFP4 experts' FP32 scales are applied around relu^2
  (relu(s_up u)^2 s_down) before the down product's q8_1 rounding. A span's rows therefore differ from the same
  tokens read in windows by rounding. A span's routed experts are summed per token in expert order, not k order,
  and the shared expert joins the residual before them.

## Drafting

A drafted window's rows go through the same layers as plain decoding's. When rows are rejected, the kept rows are
scanned again from the Mamba-2 states before the window (`nemotronh_drafted`). Two rows in one window take the decode products
with two columns, whose sums are the same per column, and the experts the tier places where it likes, so drafted
output equals plain output where the placement does; the three short prompts below gave the same greedy text.

A DFlash 2 window has up to 8 rows. With every expert on the card it gave the same greedy text as plain decoding after
prompts of 201, 4,060, 15,190 and 30,697 tokens.

## Against the reference

`basalt-bench --quality` has no reference stored for this model. Against an F32 forward of NVIDIA's NVFP4 checkpoint
itself (every weight decoded from the release's own format, the release's tokenizer), fed the engine's greedy picks, on
the NVFP4 pack:

| Prompt | Read as | Picks | Same top-1 | Mean abs. log-prob difference of the pick | Reference mass on the engine's top 20 |
| --- | --- | --- | --- | --- | --- |
| 28 tokens, English | windows | 7 | 7 | 0.00001 | 0.999999 |
| 33 tokens, code | windows | 40 | 40 | 0.0081 | 0.999999 |
| 29 tokens, Italian | windows | 40 | 40 | 0.0051 | 0.99995 |

The prompt's token ids equal the release tokenizer's in every case.

---
[← Nemotron 3](../models/nemotron-3.md) · [Home](../index.md) · [Step 3.7 Flash →](../models/step-3-7-flash.md)

"""--dflash2 into a nemotronh pack refuses, before it reads a tensor, a drafter shape the engine does not open."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import nemotronh_drafter  # noqa: E402

PACK = {"geometry": {"embedding_length": 512, "vocab_size": 512, "block_count": 8}}


class RefusedShapeTest(unittest.TestCase):
    def refusal(self, **change) -> str:
        cfg = {"architectures": ["DFlash2DraftModel"], "hidden_size": 512, "vocab_size": 512, "num_hidden_layers": 2,
               "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 128, "intermediate_size": 256,
               "sliding_window": 32, "layer_types": ["sliding_attention"] * 2, "is_causal": True, "rms_norm_eps": 1e-5,
               "rope_parameters": {"rope_type": "default", "rope_theta": 1e6},
               "dflash_config": {"target_layer_ids": [1, 3], "block_size": 8, "mask_token_id": 5, "conv_group_size": 16,
                                 "conv_kernel_size": 2, "selector_rank": 32, "selector_top_k": 4}}
        for key, value in change.items():
            (cfg["dflash_config"] if key in cfg["dflash_config"] else cfg)[key] = value
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "config.json").write_text(json.dumps(cfg))
            with self.assertRaises(SystemExit) as refused:
                nemotronh_drafter.plan(Path(d), PACK)
        return str(refused.exception)

    def test_a_shape_the_engine_takes_goes_on_to_the_tensors(self):
        self.assertIn("missing", self.refusal())

    def test_a_block_of_16_rows(self):
        self.assertIn("a block of 16 rows", self.refusal(block_size=16))

    def test_heads_of_64_values(self):
        self.assertIn("heads of 64 values", self.refusal(head_dim=64))

    def test_3_kv_heads(self):
        self.assertIn("over 3 KV heads", self.refusal(num_key_value_heads=3))

    def test_a_selector_top_k_of_100(self):
        self.assertIn("selector_top_k 100", self.refusal(selector_top_k=100))


if __name__ == "__main__":
    unittest.main()

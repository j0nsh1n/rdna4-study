import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# Import the module under test.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import quantize_fp8 as qfp8  # noqa: E402


def fp8_step_at(abs_val: float) -> float:
    """Return the FP8 E4M3 quantization step size at a given positive magnitude."""
    if abs_val <= 0:
        # subnormal step: 2^-6 * 2^-3 = 2^-9
        return 2 ** (-9)
    exp = math.floor(math.log2(abs_val))
    # normal numbers: exponent bias 7, mantissa 3 bits => step = 2^(unbiased_exp - 3)
    # unbiased_exp = exp
    if exp < -6:
        # subnormal range
        return 2 ** (-9)
    return 2 ** (exp - 3)


def dequant(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return weight.to(torch.float32) * scale.float().item()


class TestMinmax(unittest.TestCase):
    def test_minmax_scale_and_max_maps_back(self):
        # Test 1: minmax scale equals bf16(amax/448) and the largest |q| maps back
        # to within one FP8 step of amax.
        torch.manual_seed(0)
        w = torch.randn(64, 128, dtype=torch.float32)
        # make sure we have a clear max
        w[0, 0] = 3.7
        w[1, 1] = -4.2

        q, scale_t, in_scale, amax, ratio, rel_err = qfp8.quantize_tensor(w, "minmax")

        expected_scale = torch.tensor(amax / 448.0, dtype=torch.bfloat16)
        self.assertEqual(scale_t.dtype, torch.bfloat16)
        self.assertEqual(scale_t.shape, (1,))
        self.assertEqual(scale_t.item(), expected_scale.item())
        self.assertEqual(in_scale.dtype, torch.bfloat16)
        self.assertEqual(in_scale.shape, (1,))
        self.assertEqual(in_scale.item(), 1.0)
        self.assertEqual(ratio, 1.0)
        self.assertEqual(q.dtype, torch.float8_e4m3fn)
        self.assertEqual(q.shape, w.shape)

        # largest |q| maps back to within one FP8 step of amax
        max_q_abs = q.float().abs().max().item()
        s = scale_t.float().item()
        deq_max = max_q_abs * s
        step = fp8_step_at(max_q_abs)
        self.assertLessEqual(
            abs(deq_max - amax),
            step * s + 1e-6,
            msg=f"deq_max={deq_max} amax={amax} step={step} scale={s}",
        )
        # also sanity: deq_max should be close to amax
        self.assertLess(abs(deq_max - amax), amax * 0.05 + 1e-6)


class TestMSE(unittest.TestCase):
    def test_mse_beats_minmax_on_heavy_tailed(self):
        # Test 2: mse error <= minmax error on a heavy-tailed tensor (e.g. torch.randn
        # with a few values x20), and chosen ratio < 1.
        torch.manual_seed(42)
        w = torch.randn(256, 256, dtype=torch.float32)
        # make heavy-tailed: a few large outliers
        flat = w.view(-1)
        flat[:10] = flat[:10] * 20.0
        w = flat.view_as(w)

        q_mm, s_mm, _, amax_mm, ratio_mm, rel_mm = qfp8.quantize_tensor(w, "minmax")
        q_mse, s_mse, _, amax_mse, ratio_mse, rel_mse = qfp8.quantize_tensor(w, "mse")

        self.assertEqual(ratio_mm, 1.0)
        self.assertLess(ratio_mse, 1.0)
        self.assertGreaterEqual(ratio_mse, 0.70)
        self.assertAlmostEqual(amax_mm, amax_mse, places=5)

        # compare actual MSE (sum of squared errors)
        deq_mm = dequant(q_mm, s_mm)
        deq_mse = dequant(q_mse, s_mse)
        mse_mm = (deq_mm - w).square().sum().item()
        mse_mse = (deq_mse - w).square().sum().item()
        self.assertLessEqual(mse_mse, mse_mm + 1e-6)

        # also the reported rel_err should be consistent (norm-based)
        # mse mode picks by sum((deq-W)^2) so rel_err (norm ratio) should also be <=
        self.assertLessEqual(rel_mse, rel_mm + 1e-6)


class TestRoundTrip(unittest.TestCase):
    def _make_fake_model(self, src: Path) -> dict[str, torch.Tensor]:
        """Create a tiny fake model folder. Returns dict of all source tensors."""
        src.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(123)

        tensors: dict[str, torch.Tensor] = {}
        # 2 layers * 7 matched weights
        for n in range(2):
            prefix = f"model.layers.{n}"
            for proj in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                         "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]:
                name = f"{prefix}.{proj}.weight"
                tensors[name] = torch.randn(16, 16, dtype=torch.bfloat16)
        # unmatched tensors
        tensors["model.embed_tokens.weight"] = torch.randn(32, 16, dtype=torch.bfloat16)
        tensors["model.norm.weight"] = torch.ones(16, dtype=torch.bfloat16)
        tensors["lm_head.weight"] = torch.randn(32, 16, dtype=torch.bfloat16)

        # Split over 2 shards
        names = list(tensors.keys())
        mid = len(names) // 2
        shard1 = {k: tensors[k] for k in names[:mid]}
        shard2 = {k: tensors[k] for k in names[mid:]}

        save_file(shard1, str(src / "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
        save_file(shard2, str(src / "model-00002-of-00002.safetensors"), metadata={"format": "pt"})

        weight_map = {}
        for k in shard1:
            weight_map[k] = "model-00001-of-00002.safetensors"
        for k in shard2:
            weight_map[k] = "model-00002-of-00002.safetensors"
        total_size = sum(t.element_size() * t.numel() for t in tensors.values())
        index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
        (src / "model.safetensors.index.json").write_text(json.dumps(index))

        # config
        config = {
            "architectures": ["FakeModel"],
            "model_type": "fake",
            "num_hidden_layers": 2,
        }
        (src / "config.json").write_text(json.dumps(config))

        # tokenizer file (should be copied)
        (src / "tokenizer.json").write_text('{"version": "1.0", "truncation": null}')
        (src / "tokenizer_config.json").write_text('{"tokenizer_class": "Fake"}')

        # quant config file (outside src is fine, but we put it in tmp root)
        return tensors

    def test_round_trip(self):
        # Test 3: fake model round-trip
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            dst = root / "dst"
            tensors = self._make_fake_model(src)

            quant_cfg_path = root / "quant_config.json"
            quant_cfg = {
                "quantization_config": {
                    "quant_method": "fp8",
                    "activation_scheme": "static",
                }
            }
            quant_cfg_path.write_text(json.dumps(quant_cfg))

            report_path = root / "report.csv"
            rows = qfp8.convert(
                src=src,
                dst=dst,
                mode="minmax",
                quant_config_path=quant_cfg_path,
                report_path=report_path,
            )

            # every name present
            # read back all output tensors
            out_files = sorted(dst.glob("*.safetensors"))
            self.assertTrue(out_files)
            out_tensors: dict[str, torch.Tensor] = {}
            for p in out_files:
                with safe_open(str(p), framework="pt") as f:
                    for k in f.keys():
                        self.assertNotIn(k, out_tensors)
                        out_tensors[k] = f.get_tensor(k)

            # check matched weights
            matched_names = [n for n in tensors if qfp8.is_quant_target(n)]
            self.assertEqual(len(matched_names), 14)  # 2 layers * 7
            for name in matched_names:
                prefix = name[: -len(".weight")]
                # quantized weight
                self.assertIn(name, out_tensors)
                self.assertEqual(out_tensors[name].dtype, torch.float8_e4m3fn)
                self.assertEqual(out_tensors[name].shape, tensors[name].shape)
                # scales
                ws_name = f"{prefix}.weight_scale"
                is_name = f"{prefix}.input_scale"
                self.assertIn(ws_name, out_tensors)
                self.assertIn(is_name, out_tensors)
                self.assertEqual(out_tensors[ws_name].dtype, torch.bfloat16)
                self.assertEqual(out_tensors[ws_name].shape, (1,))
                self.assertEqual(out_tensors[is_name].dtype, torch.bfloat16)
                self.assertEqual(out_tensors[is_name].shape, (1,))
                self.assertEqual(out_tensors[is_name].item(), 1.0)

            # unmatched tensors byte-identical
            unmatched_names = [n for n in tensors if not qfp8.is_quant_target(n)]
            self.assertEqual(len(unmatched_names), 3)
            for name in unmatched_names:
                self.assertIn(name, out_tensors)
                self.assertEqual(out_tensors[name].dtype, tensors[name].dtype)
                self.assertEqual(out_tensors[name].shape, tensors[name].shape)
                self.assertTrue(
                    torch.equal(out_tensors[name], tensors[name]),
                    msg=f"unmatched tensor {name} not byte-identical",
                )

            # no extra tensors beyond expected
            expected_names = set()
            for name in tensors:
                if qfp8.is_quant_target(name):
                    prefix = name[: -len(".weight")]
                    expected_names.add(name)
                    expected_names.add(f"{prefix}.weight_scale")
                    expected_names.add(f"{prefix}.input_scale")
                else:
                    expected_names.add(name)
            self.assertEqual(set(out_tensors.keys()), expected_names)

            # index lists every tensor
            index_path = dst / "model.safetensors.index.json"
            self.assertTrue(index_path.exists())
            index = json.loads(index_path.read_text())
            self.assertIn("metadata", index)
            self.assertIn("weight_map", index)
            self.assertEqual(set(index["weight_map"].keys()), expected_names)
            # total_size matches sum of all tensor bytes
            total = sum(t.element_size() * t.numel() for t in out_tensors.values())
            self.assertEqual(index["metadata"]["total_size"], total)
            # weight_map points to existing shards
            for tname, shard in index["weight_map"].items():
                self.assertTrue((dst / shard).exists(), f"missing shard {shard}")

            # config has quantization_config
            config = json.loads((dst / "config.json").read_text())
            self.assertEqual(config["quantization_config"], quant_cfg["quantization_config"])
            # original config keys preserved
            self.assertEqual(config["model_type"], "fake")
            self.assertEqual(config["num_hidden_layers"], 2)

            # tokenizer file copied
            self.assertTrue((dst / "tokenizer.json").exists())
            self.assertEqual(
                json.loads((dst / "tokenizer.json").read_text()),
                {"version": "1.0", "truncation": None},
            )
            self.assertTrue((dst / "tokenizer_config.json").exists())

            # src index not copied
            # (dst should have its own index we generated; src index name is same - that's fine,
            # the point is we didn't copy src's; but they have same name. Check it's ours by content.)
            # The spec says "Do not copy src/model.safetensors.index.json" - our generated one is fine.

            # report
            self.assertTrue(report_path.exists())
            with report_path.open() as f:
                report_rows = list(csv.DictReader(f))
            self.assertEqual(len(report_rows), 14)
            reported_names = {r["name"] for r in report_rows}
            self.assertEqual(reported_names, set(matched_names))
            for r in report_rows:
                self.assertIn("amax", r)
                self.assertIn("ratio", r)
                self.assertIn("scale", r)
                self.assertIn("rel_err", r)
                self.assertGreater(float(r["amax"]), 0)
                self.assertGreater(float(r["scale"]), 0)
                self.assertGreaterEqual(float(r["rel_err"]), 0)


class TestDstRefusal(unittest.TestCase):
    def test_dst_existing_nonempty_refused(self):
        # Test 4: --dst existing and non-empty is refused with a non-zero exit.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            dst = root / "dst"
            src.mkdir()
            dst.mkdir()
            # make dst non-empty
            (dst / "existing.txt").write_text("hello")

            # minimal src to make args parseable
            (src / "config.json").write_text("{}")
            save_file({"x": torch.ones(2)}, str(src / "model.safetensors"))
            qcfg = root / "q.json"
            qcfg.write_text(json.dumps({"quantization_config": {"quant_method": "fp8"}}))

            script = Path(__file__).resolve().parent / "quantize_fp8.py"
            proc = subprocess.run(
                [sys.executable, str(script),
                 "--src", str(src),
                 "--dst", str(dst),
                 "--mode", "minmax",
                 "--quant-config", str(qcfg)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            # dst content should be untouched
            self.assertEqual((dst / "existing.txt").read_text(), "hello")


class TestZeroTensor(unittest.TestCase):
    def test_zero_tensor(self):
        # Test 5: A zero tensor gives scale 1.0 and no NaN.
        w = torch.zeros(32, 32, dtype=torch.float32)
        for mode in ("minmax", "mse"):
            q, scale_t, in_scale, amax, ratio, rel_err = qfp8.quantize_tensor(w, mode)
            self.assertEqual(amax, 0.0)
            self.assertEqual(scale_t.dtype, torch.bfloat16)
            self.assertEqual(scale_t.item(), 1.0)
            self.assertEqual(q.dtype, torch.float8_e4m3fn)
            self.assertEqual(q.shape, w.shape)
            # no NaN
            self.assertFalse(torch.isnan(q.float()).any())
            # all zeros
            self.assertTrue(torch.equal(q.float(), torch.zeros_like(q.float())))
            # input scale still 1.0
            self.assertEqual(in_scale.item(), 1.0)
            # rel_err should be finite (0.0)
            self.assertTrue(math.isfinite(rel_err))
            self.assertEqual(rel_err, 0.0)


class TestPattern(unittest.TestCase):
    def test_quant_target_pattern(self):
        # Positive matches
        for n in [0, 1, 99]:
            for proj in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                         "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]:
                name = f"model.layers.{n}.{proj}.weight"
                self.assertTrue(qfp8.is_quant_target(name), name)

        # Negative matches
        negatives = [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
            "model.layers.0.self_attn.q_proj.bias",
            "model.layers.0.self_attn.q_proj.weight_scale",
            "model.layers.0.mlp.gate_proj.weight.extra",
            "other.layers.0.self_attn.q_proj.weight",
            "model.layers.x.self_attn.q_proj.weight",
            "model.layers.0.self_attn.q_proj.weight.something",
        ]
        for name in negatives:
            self.assertFalse(qfp8.is_quant_target(name), name)


if __name__ == "__main__":
    unittest.main()

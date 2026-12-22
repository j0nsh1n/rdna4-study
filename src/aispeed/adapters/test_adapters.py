"""CPU-only tests for the adapters: result encoding, argument refusals, prompt slicing. Run: python3 -m unittest (in this folder)."""
import contextlib
import importlib.util
import io
import json
import math
import os
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import aispeed_common as common  # noqa: E402
import torch_adapter  # noqa: E402
import vllm_adapter  # noqa: E402

BASE = ["--model", "m", "--text", "t", "--out", os.path.join(HERE, "unused.json")]
SCRATCH = os.environ.get("TMPDIR") or os.path.join(HERE, "..", "..", "..", "build", "ai-speed", "tmp")


class ImportsAreLight(unittest.TestCase):
    def test_no_torch_or_vllm_loaded(self):
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("vllm", sys.modules)


class Encoding(unittest.TestCase):
    def test_nan_and_inf_become_null_and_set_nan_seen(self):
        rec = common.new_record(torch_adapter.build_parser().parse_args(["--task", "prefill", *BASE]))
        rec.update(tok_s=float("nan"), reps_s=[1.0, float("inf")], ppl=2.5)
        line = common.encode(rec)
        self.assertNotIn("NaN", line)
        self.assertNotIn("Infinity", line)
        back = json.loads(line)
        self.assertIsNone(back["tok_s"])
        self.assertEqual(back["reps_s"], [1.0, None])
        self.assertEqual(back["ppl"], 2.5)
        self.assertTrue(back["nan_seen"])

    def test_finite_record_keeps_nan_seen_false(self):
        rec = common.new_record(torch_adapter.build_parser().parse_args(["--task", "prefill", *BASE]))
        rec.update(tok_s=3.0, windows=[[1, 2]])
        back = json.loads(common.encode(rec))
        self.assertFalse(back["nan_seen"])
        self.assertEqual(back["tok_s"], 3.0)
        self.assertEqual(back["windows"], [[1, 2]])

    def test_emit_writes_file_and_prints_last_line(self):
        a = torch_adapter.build_parser().parse_args(["--task", "prefill", *BASE])
        rec = common.new_record(a)
        rec["tok_s"] = float("inf")
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                common.emit(rec, a.out)
            with open(a.out, encoding="utf-8") as f:
                written = json.loads(f.read())
        finally:
            if os.path.exists(a.out):
                os.remove(a.out)
        self.assertEqual(out.getvalue().splitlines()[-1], "AISPEED " + json.dumps(written, separators=(",", ":")))
        self.assertIsNone(written["tok_s"])
        self.assertTrue(written["nan_seen"])


class ArgumentRefusals(unittest.TestCase):
    def test_warmups_below_three_refused(self):
        a = vllm_adapter.build_parser().parse_args(["--task", "prefill", *BASE, "--warmups", "2"])
        self.assertIn("--warmups 2", common.check_args(a))

    def test_warmups_three_accepted(self):
        a = vllm_adapter.build_parser().parse_args(["--task", "prefill", *BASE, "--warmups", "3"])
        self.assertIsNone(common.check_args(a))

    def test_torch_runs_fp8_on_model_tasks(self):
        for task in ("prefill", "decode", "quality"):
            a = torch_adapter.build_parser().parse_args(["--task", task, *BASE, "--fp8"])
            self.assertIsNone(torch_adapter.torch_problem(a), task)

    def test_torch_decode_mode_defaults_to_eager_and_graph_is_decode_only(self):
        self.assertEqual(torch_adapter.build_parser().parse_args(["--task", "decode", *BASE]).decode_mode, "eager")
        a = torch_adapter.build_parser().parse_args(["--task", "prefill", *BASE, "--decode-mode", "graph"])
        self.assertIn("--decode-mode graph", torch_adapter.torch_problem(a))

    def test_torch_fp8check_needs_fp8_flag(self):
        a = torch_adapter.build_parser().parse_args(["--task", "fp8check", *BASE])
        self.assertIn("pass --fp8", torch_adapter.torch_problem(a))

    def test_torch_fp8check_with_flag_passes_argument_rules(self):
        a = torch_adapter.build_parser().parse_args(["--task", "fp8check", *BASE, "--fp8"])
        self.assertIsNone(torch_adapter.torch_problem(a))

    def test_torch_bf16_run_passes(self):
        a = torch_adapter.build_parser().parse_args(["--task", "decode", *BASE, "--gen-len", "8"])
        self.assertIsNone(torch_adapter.torch_problem(a))

    def test_decode_needs_gen_len_two(self):
        a = vllm_adapter.build_parser().parse_args(["--task", "decode", *BASE, "--gen-len", "1"])
        self.assertIn("--gen-len", common.check_args(a))

    def test_vllm_has_no_fp8check(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
            vllm_adapter.build_parser().parse_args(["--task", "fp8check", *BASE])


class PromptsAndPaths(unittest.TestCase):
    def test_streams_use_distinct_offsets(self):
        self.assertEqual(common.stream_prompts(list(range(100)), 3, 4), [[1, 2, 3, 4], [8, 9, 10, 11], [15, 16, 17, 18]])

    def test_short_text_refused(self):
        with self.assertRaises(ValueError):
            common.stream_prompts(list(range(10)), 3, 4)

    def test_missing_amd_smi_fails_loudly(self):
        with mock.patch.object(sys, "prefix", os.path.join(HERE, "no-such-venv")), \
                mock.patch.object(importlib.util, "find_spec", return_value=None), self.assertRaises(FileNotFoundError):
            vllm_adapter.add_amd_smi()

    def test_installed_amd_smi_is_left_first(self):
        # ROCm 10.2's venv ships a working amdsmi package; the wheel-folder copy put first makes vLLM find no GPU.
        before = list(sys.path)
        with mock.patch.object(sys, "prefix", os.path.join(HERE, "no-such-venv")), \
                mock.patch.object(importlib.util, "find_spec", return_value=object()):
            vllm_adapter.add_amd_smi()
        self.assertEqual(sys.path, before)


def fake_torch():
    """Stands in for torch: every operation answers, and the checks answer "finite and equal" until a test says otherwise."""
    torch = mock.MagicMock()
    torch.isnan.return_value.any.return_value.item.return_value = False
    torch.isfinite.return_value.all.return_value.item.return_value = True
    torch.equal.return_value = True
    return torch


def ticking_clock():
    """perf_counter that moves one second a call, so `--seconds 3` allows two GEMM calls per shape and label."""
    ticks = iter(range(10_000))
    return mock.patch.object(torch_adapter.time, "perf_counter", lambda: next(ticks))


class Gemm(unittest.TestCase):
    def run_check(self, torch):
        a = torch_adapter.build_parser().parse_args(["--task", "fp8check", *BASE, "--fp8", "--seconds", "3"])
        rec = common.new_record(a)
        rec["checks"] = {}
        with ticking_clock():
            torch_adapter.gemm_check(a, rec, mock.MagicMock(), torch)
        return rec["checks"]["detgemm"]

    def test_a_clean_check_runs_every_shape_and_label(self):
        rows = self.run_check(fake_torch())
        self.assertEqual(len(rows), 6)
        self.assertEqual({r["calls"] for r in rows.values()}, {2})

    def test_the_first_nan_ends_the_check(self):
        torch = fake_torch()
        # the reference is clean, the first repeat is not
        torch.isnan.return_value.any.return_value.item.side_effect = [False, True] + [False] * 100
        with self.assertRaises(common.NonFinite):
            self.run_check(torch)
        self.assertEqual(torch._scaled_mm.call_count, 2)

    def test_a_nan_reference_ends_the_check_before_any_repeat(self):
        torch = fake_torch()
        torch.isnan.return_value.any.return_value.item.return_value = True
        with self.assertRaises(common.NonFinite):
            self.run_check(torch)
        self.assertEqual(torch._scaled_mm.call_count, 1)

    def test_the_first_differing_result_ends_the_check(self):
        torch = fake_torch()
        torch.equal.side_effect = [False] + [True] * 100
        with self.assertRaisesRegex(RuntimeError, "not reproducible at call 1"):
            self.run_check(torch)
        self.assertEqual(torch.equal.call_count, 1)
        self.assertEqual(torch._scaled_mm.call_count, 2)


class PplPass(unittest.TestCase):
    def run_pass(self, sums, expect=None, finite=True):
        """One pass over three chunks whose summed NLLs are `sums`; returns (result or error, chunks run)."""
        a = torch_adapter.build_parser().parse_args(["--task", "quality", *BASE, "--chunks", "3", "--ctx", "4"])
        torch = fake_torch()
        torch.isfinite.return_value.all.return_value.item.return_value = finite
        it = iter(sums)
        made = []

        def nll_for_chunk(*_):
            made.append(1)
            nll = mock.MagicMock()
            nll.double.return_value.sum.return_value.item.return_value = next(it)
            nll.numel.return_value = 1
            return nll, None

        t = types.SimpleNamespace(chunk_inputs=lambda *_: [0, 1, 2, 3], nll_for_chunk=nll_for_chunk)
        try:
            out = torch_adapter.ppl_pass(a, t, torch, mock.MagicMock(), list(range(12)), 0, None, expect=expect)
        except RuntimeError as e:
            return e, len(made)
        return out, len(made)

    def test_a_clean_pass_keeps_each_chunk(self):
        out, made = self.run_pass([1.0, 2.0, 3.0])
        self.assertEqual((out["chunk_nll"], made), ([1.0, 2.0, 3.0], 3))
        self.assertAlmostEqual(out["ppl"], math.exp(2.0))

    def test_a_nan_chunk_ends_the_pass(self):
        err, made = self.run_pass([1.0, float("nan"), 3.0])
        self.assertIsInstance(err, common.NonFinite)
        self.assertEqual(made, 2)

    def test_nonfinite_logits_end_the_pass(self):
        err, made = self.run_pass([1.0, 2.0, 3.0], finite=False)
        self.assertIsInstance(err, common.NonFinite)
        self.assertEqual(made, 0)

    def test_the_first_chunk_that_differs_ends_the_second_pass(self):
        err, made = self.run_pass([1.5, 2.0, 3.0], expect=[1.0, 2.0, 3.0])
        self.assertIn("differs between two passes in chunk 0", str(err))
        self.assertEqual(made, 1)


class Fp8Check(unittest.TestCase):
    def test_the_second_pass_is_held_to_the_first(self):
        a = torch_adapter.build_parser().parse_args(["--task", "fp8check", *BASE, "--fp8"])
        rec = common.new_record(a)
        seen = []

        def fake_pass(*_, expect=None):
            seen.append(expect)
            return {"ppl": 9.5, "window": [1, 2], "chunk_nll": [4.0]}

        t = types.SimpleNamespace(load_model=lambda *_: (None, None, 0), ppl_tokens=lambda *_: ([], 0))
        with mock.patch.object(torch_adapter, "ppl_pass", fake_pass), mock.patch.object(torch_adapter, "gemm_check"):
            torch_adapter.run_fp8check(a, rec, t, None)
        self.assertEqual((seen, rec["ppl"], rec["checks"]["ppl"]), ([None, [4.0]], 9.5, [9.5, 9.5]))

    def test_a_bad_gemm_stops_before_the_model_loads(self):
        a = torch_adapter.build_parser().parse_args(["--task", "fp8check", *BASE, "--fp8"])
        t = mock.MagicMock()
        with mock.patch.object(torch_adapter, "gemm_check", side_effect=common.NonFinite("x")):
            with self.assertRaises(common.NonFinite):
                torch_adapter.run_fp8check(a, common.new_record(a), t, None)
        t.load_model.assert_not_called()


class SpeedLoops(unittest.TestCase):
    def test_nonfinite_logits_stop_the_prefill_loop(self):
        a = torch_adapter.build_parser().parse_args(["--task", "prefill", *BASE, "--prompt-len", "4"])
        rec = common.new_record(a)
        torch = fake_torch()
        torch.isfinite.return_value.all.return_value.item.return_value = False
        with self.assertRaises(common.NonFinite):
            torch_adapter.run_prefill(a, rec, mock.MagicMock(), list(range(100)), torch)
        self.assertEqual(rec["reps_s"], [])

    def test_nonfinite_logits_stop_the_decode_loop(self):
        a = torch_adapter.build_parser().parse_args(["--task", "decode", *BASE, "--prompt-len", "4", "--gen-len", "2"])
        rec = common.new_record(a)
        torch = fake_torch()
        torch.isfinite.return_value.all.return_value.item.return_value = False
        with self.assertRaises(common.NonFinite):
            torch_adapter.run_decode(a, rec, mock.MagicMock(), None, list(range(100)), torch, mock.MagicMock(), mock.MagicMock())
        self.assertEqual(rec["reps_s"], [])

    def test_a_decode_time_that_is_not_positive_is_refused(self):
        self.assertEqual(common.decode_span(3.0, 1.0), 2.0)
        for t_n in (1.0, 0.5):
            with self.assertRaises(RuntimeError):
                common.decode_span(t_n, 1.0)

    def test_the_vllm_decode_loop_refuses_it(self):
        a = vllm_adapter.build_parser().parse_args(["--task", "decode", *BASE, "--prompt-len", "4", "--gen-len", "2"])
        out = [types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=[1, 2])])]
        with mock.patch.object(vllm_adapter, "gen", lambda *_: (1.0, [1, 2], out)):
            with self.assertRaisesRegex(RuntimeError, "no decode time"):
                vllm_adapter.run_decode(a, common.new_record(a), None, list(range(100)), mock.MagicMock())

    def test_a_nonfinite_error_marks_the_record(self):
        a = torch_adapter.build_parser().parse_args(["--task", "prefill", *BASE])
        a.out = os.path.join(SCRATCH, f"aispeed-nonfinite-{os.getpid()}.json")
        rec = common.new_record(a)

        def body(*_):
            raise common.NonFinite("bad")

        try:
            with contextlib.redirect_stdout(io.StringIO()):
                code = common.run_and_emit(a, rec, body, lambda _: None)
        finally:
            if os.path.exists(a.out):
                os.remove(a.out)
        self.assertEqual((code, rec["nan_seen"]), (1, True))


class Abbreviations(unittest.TestCase):
    def test_a_shortened_fp8_flag_is_not_fp8(self):
        err = io.StringIO()
        for parser in (torch_adapter.build_parser(), vllm_adapter.build_parser()):
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
                parser.parse_args(["--task", "prefill", *BASE, "--fp"])


class WeightsType(unittest.TestCase):
    def of(self, config):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
            with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
                json.dump(config, f)
            return vllm_adapter.weights_type(d)

    def test_config_json_names_the_stored_type(self):
        def quant(kind, bits):
            return {"torch_dtype": "bfloat16", "quantization_config": {"config_groups": {"group_0": {"weights": {"type": kind, "num_bits": bits}}}}}

        self.assertEqual(self.of(quant("float", 8)), "fp8")
        self.assertEqual(self.of(quant("int", 8)), "quantized-int8")
        self.assertEqual(self.of({"torch_dtype": "bfloat16"}), "bf16")
        self.assertEqual(self.of({"dtype": "float16"}), "fp16")
        self.assertEqual(self.of({"quantization_config": {"quant_method": "awq"}}), "quantized-awq")

    def test_a_vllm_run_records_it(self):
        a = vllm_adapter.build_parser().parse_args(["--task", "prefill", *BASE])
        rec = common.new_record(a)
        study = mock.MagicMock()
        study.load_ids.return_value = ([0], 0)
        with mock.patch.dict(sys.modules, {"vllm": mock.MagicMock(__version__="0")}), \
                mock.patch.object(vllm_adapter, "add_amd_smi"), mock.patch.object(vllm_adapter, "run_prefill"), \
                mock.patch.object(vllm_adapter, "import_study_llm4_vllm", return_value=study), \
                mock.patch.object(vllm_adapter, "weights_type", return_value="fp8"):
            vllm_adapter.run(a, rec)
        self.assertEqual(rec["tool_model_type"], "fp8")

    def test_quality_leaves_room_for_its_one_output_token(self):
        # vLLM 0.32 refuses a prompt that fills max_model_len when one token is requested after it.
        a = vllm_adapter.build_parser().parse_args(["--task", "quality", *BASE, "--ctx", "512"])
        study = mock.MagicMock()
        study.load_ids.return_value = ([0], 0)
        with mock.patch.dict(sys.modules, {"vllm": mock.MagicMock(__version__="0")}), \
                mock.patch.object(vllm_adapter, "add_amd_smi"), mock.patch.object(vllm_adapter, "run_quality"), \
                mock.patch.object(vllm_adapter, "import_study_llm4_vllm", return_value=study), \
                mock.patch.object(vllm_adapter, "weights_type", return_value="fp8"):
            vllm_adapter.run(a, common.new_record(a))
        self.assertEqual(study.make_llm.call_args.args[0].max_len, 513)

    def test_graph_mode_and_kv_type_reach_the_engine(self):
        a = vllm_adapter.build_parser().parse_args(
            ["--task", "decode", *BASE, "--cudagraph-mode", "FULL_DECODE_ONLY", "--kv-cache-dtype", "fp8"])
        study = mock.MagicMock()
        study.load_ids.return_value = ([0], 0)
        with mock.patch.dict(sys.modules, {"vllm": mock.MagicMock(__version__="0")}), \
                mock.patch.object(vllm_adapter, "add_amd_smi"), mock.patch.object(vllm_adapter, "run_decode"), \
                mock.patch.object(vllm_adapter, "import_study_llm4_vllm", return_value=study), \
                mock.patch.object(vllm_adapter, "weights_type", return_value="fp8"):
            vllm_adapter.run(a, common.new_record(a))
        engine = study.make_llm.call_args.args[0]
        self.assertEqual((engine.cudagraph_mode, engine.kv_cache_dtype), ("FULL_DECODE_ONLY", "fp8"))
        defaults = vllm_adapter.build_parser().parse_args(["--task", "decode", *BASE])
        self.assertEqual((defaults.cudagraph_mode, defaults.kv_cache_dtype), (None, None))


@unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy is not installed")
class ReferenceScores(unittest.TestCase):
    def test_reference_perplexity_comes_from_the_logits_file(self):
        # n_ctx 4, scoring starts at 2: one scored position per chunk, whose target is token index 3.
        # Vocabulary 4, so each position is 2 + 2 header words (scale, minimum) and 4 codes.
        scale, minimum, code = 0.001, -10.0, 8000  # reference log p = 0.001 * 8000 - 10 = -2
        ids = [5, 6, 7, 2]
        codes = [0, 0, code, 0]
        blob = b"_logits_" + struct.pack("<3i", 4, 4, 1) + struct.pack("<4i", *ids)
        blob += struct.pack("<2f", scale, minimum) + struct.pack("<4H", *codes)
        with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
            path = os.path.join(d, "base.bin")
            with open(path, "wb") as f:
                f.write(blob)
            mean_abs, ppl_ref = vllm_adapter.ref_scores(path, ids, 4, 2, [ids], [[-2.5]])
        self.assertAlmostEqual(mean_abs, 0.5, places=4)
        self.assertAlmostEqual(ppl_ref, math.exp(2.0), places=3)


if __name__ == "__main__":
    unittest.main()

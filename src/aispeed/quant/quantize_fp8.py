#!/usr/bin/env python3
"""Per-tensor FP8 (E4M3) weight quantizer for safetensors checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FP8_MAX = 448.0
FP8_DTYPE = torch.float8_e4m3fn
SHARD_LIMIT = 5 * 1024**3  # 5 GiB

# model.layers.<n>.(self_attn.(q|k|v|o)_proj|mlp.(gate|up|down)_proj).weight
_QUANT_RE = re.compile(
    r"^model\.layers\.\d+\."
    r"(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)"
    r"\.weight$"
)


def is_quant_target(name: str) -> bool:
    return _QUANT_RE.match(name) is not None


def bf16_round_scalar(value: float) -> torch.Tensor:
    """Round a float scale to bfloat16 and return as a 1-element bf16 tensor."""
    return torch.tensor([value], dtype=torch.bfloat16)


def quantize_tensor(
    w: torch.Tensor, mode: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float, float]:
    """Quantize a 2D (or any-shape) weight tensor to FP8 E4M3.

    Returns (q, weight_scale, input_scale, amax, ratio, rel_err).
    - q: float8_e4m3fn, same shape as w
    - weight_scale: bfloat16 [1]
    - input_scale: bfloat16 [1] (value 1.0)
    - amax, ratio, scale(float), rel_err for reporting
    """
    w32 = w.to(torch.float32)
    amax = w32.abs().max().item()
    input_scale = torch.tensor([1.0], dtype=torch.bfloat16)

    if amax == 0.0 or not math.isfinite(amax):
        scale_t = torch.tensor([1.0], dtype=torch.bfloat16)
        q = torch.zeros_like(w32, dtype=FP8_DTYPE)
        return q, scale_t, input_scale, float(amax), 1.0, 0.0

    if mode == "minmax":
        ratio = 1.0
        scale_t = bf16_round_scalar(amax / FP8_MAX)
        q, rel_err = _quantize_with_scale(w32, scale_t)
        return q, scale_t, input_scale, amax, ratio, rel_err

    if mode == "mse":
        best_ratio = 1.0
        best_err = float("inf")
        best_scale_t: torch.Tensor | None = None
        best_q: torch.Tensor | None = None
        best_rel = 0.0
        for i in range(31):
            r = 0.70 + (0.30 * i / 30)
            if i == 30:
                r = 1.0
            s_candidate = r * amax / FP8_MAX
            scale_t = bf16_round_scalar(s_candidate)
            s_val = scale_t.float().item()
            if s_val == 0.0 or not math.isfinite(s_val):
                continue
            q, rel_err = _quantize_with_scale(w32, scale_t)
            deq = q.to(torch.float32) * s_val
            err = (deq - w32).square().sum().item()
            # ratios rise, so "<=" keeps the larger ratio on a tie
            if err <= best_err:
                best_err = err
                best_ratio = r
                best_scale_t = scale_t
                best_q = q
                best_rel = rel_err
        if best_scale_t is None or best_q is None:
            scale_t = bf16_round_scalar(amax / FP8_MAX)
            q, rel_err = _quantize_with_scale(w32, scale_t)
            return q, scale_t, input_scale, amax, 1.0, rel_err
        return best_q, best_scale_t, input_scale, amax, best_ratio, best_rel

    raise ValueError(f"unknown mode: {mode!r}")


def _quantize_with_scale(
    w32: torch.Tensor, scale_t: torch.Tensor
) -> tuple[torch.Tensor, float]:
    """Quantize w32 using a bf16 scale tensor (shape [1]). Returns (q, rel_err)."""
    s = scale_t.float().item()
    q = (w32 / s).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
    deq = q.to(torch.float32) * s
    diff = (deq - w32).float()
    err_norm = diff.norm().item()
    w_norm = w32.norm().item()
    if w_norm == 0.0:
        rel_err = 0.0
    else:
        rel_err = err_norm / w_norm
    return q, rel_err


def tensor_nbytes(t: torch.Tensor) -> int:
    return t.element_size() * t.numel()


def shard_name(index: int, total: int) -> str:
    # index and total are 1-based
    width = max(5, len(str(total)))
    return f"model-{index:0{width}d}-of-{total:0{width}d}.safetensors"


def find_safetensors_files(src: Path) -> list[Path]:
    files = sorted(src.glob("*.safetensors"))
    return files


def load_quant_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if "quantization_config" not in data:
        raise ValueError(
            f"{path} must contain a top-level 'quantization_config' key"
        )
    qc = data["quantization_config"]
    if not isinstance(qc, dict):
        raise ValueError("quantization_config must be a JSON object")
    return qc


def prepare_dst(dst: Path) -> None:
    if dst.exists():
        if not dst.is_dir():
            print(f"error: --dst exists and is not a directory: {dst}", file=sys.stderr)
            sys.exit(2)
        if any(dst.iterdir()):
            print(f"error: --dst exists and is not empty: {dst}", file=sys.stderr)
            sys.exit(2)
    else:
        dst.mkdir(parents=True, exist_ok=False)


def copy_non_safetensors(src: Path, dst: Path) -> None:
    for p in sorted(src.iterdir()):
        if p.is_dir():
            continue
        name = p.name
        if name.endswith(".safetensors"):
            continue
        if name == "model.safetensors.index.json":
            continue
        if name == "config.json":
            continue
        shutil.copy2(p, dst / name)


def write_config(src: Path, dst: Path, quant_config: dict) -> None:
    src_config = src / "config.json"
    if not src_config.exists():
        raise FileNotFoundError(f"missing config.json in {src}")
    with src_config.open("r", encoding="utf-8") as f:
        config = json.load(f)
    config["quantization_config"] = quant_config
    with (dst / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
        f.write("\n")


class ShardWriter:
    def __init__(self, dst: Path, limit: int = SHARD_LIMIT):
        self.dst = dst
        self.limit = limit
        self.current: dict[str, torch.Tensor] = {}
        self.current_size = 0
        self.total_size = 0
        self.weight_map: dict[str, str] = {}
        self._tmp_shards: list[tuple[Path, list[str]]] = []  # (tmp_path, names)

    def add(self, name: str, tensor: torch.Tensor) -> None:
        size = tensor_nbytes(tensor)
        if self.current and (self.current_size + size > self.limit):
            self._flush()
        self.current[name] = tensor
        self.current_size += size
        self.total_size += size

    def _flush(self) -> None:
        if not self.current:
            return
        idx = len(self._tmp_shards) + 1
        tmp_name = f".tmp-shard-{idx:05d}.safetensors"
        tmp_path = self.dst / tmp_name
        save_file(self.current, str(tmp_path), metadata={"format": "pt"})
        names = list(self.current.keys())
        self._tmp_shards.append((tmp_path, names))
        self.current = {}
        self.current_size = 0

    def finalize(self) -> None:
        self._flush()
        total = len(self._tmp_shards)
        if total == 0:
            index = {"metadata": {"total_size": 0}, "weight_map": {}}
            with (self.dst / "model.safetensors.index.json").open("w", encoding="utf-8") as f:
                json.dump(index, f, indent=2)
                f.write("\n")
            return

        # Rename temp shards to final names and build weight_map.
        for i, (tmp_path, names) in enumerate(self._tmp_shards, start=1):
            final = shard_name(i, total)
            final_path = self.dst / final
            tmp_path.rename(final_path)
            for n in names:
                self.weight_map[n] = final

        index = {
            "metadata": {"total_size": self.total_size},
            "weight_map": self.weight_map,
        }
        with (self.dst / "model.safetensors.index.json").open("w", encoding="utf-8") as f:
            json.dump(index, f, indent=2)
            f.write("\n")


def convert(
    src: Path,
    dst: Path,
    mode: str,
    quant_config_path: Path,
    report_path: Path | None,
) -> list[dict]:
    if mode not in ("minmax", "mse"):
        raise ValueError(f"mode must be 'minmax' or 'mse', got {mode!r}")

    quant_config = load_quant_config(quant_config_path)
    prepare_dst(dst)

    src_files = find_safetensors_files(src)
    if not src_files:
        raise FileNotFoundError(f"no *.safetensors files found in {src}")

    writer = ShardWriter(dst)
    report_rows: list[dict] = []

    for sf_path in src_files:
        with safe_open(str(sf_path), framework="pt") as f:
            for name in f.keys():
                t = f.get_tensor(name)
                if is_quant_target(name):
                    prefix = name[: -len(".weight")]
                    q, w_scale, in_scale, amax, ratio, rel_err = quantize_tensor(t, mode)
                    writer.add(name, q)
                    writer.add(f"{prefix}.weight_scale", w_scale)
                    writer.add(f"{prefix}.input_scale", in_scale)
                    report_rows.append(
                        {
                            "name": name,
                            "amax": amax,
                            "ratio": ratio,
                            "scale": w_scale.float().item(),
                            "rel_err": rel_err,
                        }
                    )
                else:
                    writer.add(name, t)
                del t

    writer.finalize()

    write_config(src, dst, quant_config)

    copy_non_safetensors(src, dst)

    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", newline="", encoding="utf-8") as f:
            fieldnames = ["name", "amax", "ratio", "scale", "rel_err"]
            wcsv = csv.DictWriter(f, fieldnames=fieldnames)
            wcsv.writeheader()
            for row in report_rows:
                wcsv.writerow(row)

    return report_rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Per-tensor FP8 (E4M3) weight quantizer for safetensors checkpoints."
    )
    p.add_argument("--src", required=True, type=Path, help="Source HF model folder")
    p.add_argument("--dst", required=True, type=Path, help="Destination folder")
    p.add_argument(
        "--mode",
        required=True,
        choices=["minmax", "mse"],
        help="Scale selection mode",
    )
    p.add_argument(
        "--quant-config",
        required=True,
        type=Path,
        help="JSON file containing a quantization_config object",
    )
    p.add_argument("--report", type=Path, default=None, help="Output CSV report path")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        convert(
            src=args.src,
            dst=args.dst,
            mode=args.mode,
            quant_config_path=args.quant_config,
            report_path=args.report,
        )
    except SystemExit:
        raise
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

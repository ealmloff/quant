"""Reproduce single-core context-transformer fits, checkpoint sizes and scores.

Run under taskset against a release binary compiled with BL=1 BH=8 BMH=1.
The timing boundary is process launch to publication of the checkpoint.
"""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

MANIFEST = Path("eval/float-b128-windows.txt")
CASES = {
    "binary0": ("binary", 512, 1, 250, 0),
    "binary1": ("binary", 512, 1, 250, 1),
    "fp4-8": ("E2M1", 8, 1, 989, 0),
    "fp4-12": ("E2M1", 12, 1, 989, 0),
    "fp4-32": ("E2M1", 32, 1, 989, 0),
    "fp4-32-long": ("E2M1", 32, 2, 1400, 0),
}


def timed(cmd, output, log, env):
    usage = log.with_suffix(".usage")
    start = time.time_ns()
    with log.open("w") as f:
        subprocess.run(
            ["/usr/bin/time", "-f", "%e %U %S %M", "-o", str(usage), *cmd],
            stdout=f,
            stderr=subprocess.STDOUT,
            env=env,
            check=True,
        )
    elapsed, user, system, peak = map(float, usage.read_text().split())
    return dict(
        checkpoint_seconds=(output.stat().st_mtime_ns - start) * 1e-9,
        process_seconds=elapsed,
        user_seconds=user,
        system_seconds=system,
        peak_kib=int(peak),
    )


def measure_inference(scorer, out, metrics, env):
    binary = metrics["kind"] == "binary"
    modes = {"": []}
    if binary:
        modes["dense_"] = ["densegates=1"]
    for name, options in modes.items():
        rows = out / "verify-scoring.tmp"
        subprocess.check_output(
            [*scorer, *options, "contextwindows=full", f"windowloss={rows}"], env=env
        )
        assert rows.read_bytes() == (out / "full.tsv").read_bytes()
        rows.unlink()
    # Warm both paths, then alternate order so boost clock changes don't
    # systematically benefit the same kernel. Report three scored trials.
    trials = {name: [] for name in modes}
    for trial in range(4):
        for name in list(modes) if trial % 2 == 0 else reversed(modes):
            result = subprocess.check_output(
                [*scorer, *modes[name], f"contextwindows={MANIFEST}"],
                env=env,
                text=True,
            )
            if trial:
                trials[name].append(float(result.split()[-1]))
    for name, times in trials.items():
        metrics[name + "us_per_byte_trials"] = times
        metrics[name + "us_per_byte"] = statistics.median(times)
    (out / "result.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )


def run(root, trainer, tags, budget, retime=False):
    if len(os.sched_getaffinity(0)) != 1:
        raise ValueError("pin to one CPU using taskset")
    root.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    vocab = root / f"ctx{budget}.bin"
    targets = root / f"targets{budget}.bin"
    if (root / "prepare.json").exists() and not (vocab.is_file() and targets.is_file()):
        raise ValueError("use a separate output directory per vocabulary budget")
    if not (root / "prepare.json").exists():
        stats = timed(
            [sys.executable, "eval/fit_context_tree.py", str(root), str(budget)],
            targets,
            root / "prepare.log",
            env,
        )
        (root / "prepare.json").write_text(json.dumps(stats))
    prep = json.loads((root / "prepare.json").read_text())
    for tag in tags:
        kind, d, layers, steps, seed = CASES[tag]
        rounds, windows = (2, 2048) if budget == 14000 else (3, 3072)
        if budget == 14000:
            if kind == "binary":
                steps = 100
            elif layers == 1:
                steps = (100 * 16 + 4 * (2048 + 1024)) // 32
        out = root / tag
        out.mkdir(exist_ok=True)
        if not retime and (out / "result.json").is_file():
            continue
        if kind == "binary":
            args = [
                f"contexts={vocab}",
                f"d={d}",
                "fan=8",
                "hx=0",
                "pinit=1",
                "attfallback=1",
                "attchannels=0",
                "previous=1",
                "ls=4.8",
            ]
            fit = [
                trainer,
                *args,
                f"unaryinit={targets}",
                "compact=1",
                "rowshift=1",
                "codecost=.001",
                "bodyonly=1",
                "vk=lookup",
                "gs=2.8",
                "r0=.0005",
                "rb=.02",
                "dec=6",
                "ev=250",
                f"steps={steps}",
                "bsz=16",
                "threads=1",
                f"fitgates={rounds}",
                f"fitwindows={windows}",
                f"seed={seed}",
                f"name={tag}",
                f"out={out}",
            ]
            ckpt = out / f"binwa_gate_{d}_{seed}_{tag}.weights"
            fit_env = env
            scorer = [trainer, *args, f"load={ckpt}"]
        else:
            ckpt = out / f"fp4_sum_{d}_{seed}_ste.json.e2m1"
            fit = [
                sys.executable,
                "train.py",
                "fp4",
                "sum",
                str(seed),
                str(steps),
                str(d),
            ]
            fit_env = dict(
                env,
                BS="32",
                NL=str(layers),
                NH="4",
                PIECE_BIAS_PRIOR="1",
                WEIGHT_LR=".0025",
                LRB=".0025",
                FINAL_WINDOWS=str(MANIFEST),
                CONTEXTS=str(vocab),
                CONTEXT_TARGETS=str(targets),
                RUNS=str(out),
            )
            scorer = [
                trainer,
                f"contexts={vocab}",
                "d=128",
                "hx=0",
                f"fp4context={ckpt}",
                f"fp4d={d}",
                f"fp4layers={layers}",
                "fp4heads=4",
            ]
        if retime:
            metrics = json.loads((out / "result.json").read_text())
            measure_inference(scorer, out, metrics, env)
            continue
        stats = timed(fit, ckpt, out / "fit.log", fit_env)
        metrics = dict(
            run=tag,
            context_budget=budget,
            kind=kind,
            width=d,
            layers=layers,
            seed=seed,
            context_rows=int.from_bytes(targets.read_bytes()[12:16], "little"),
            updates=steps,
            batch=16 if kind == "binary" else 32,
            sampled_windows=(
                steps * 16 + 2 * rounds * (windows + windows // 2)
                if kind == "binary"
                else steps * 32
            ),
            checkpoint=ckpt.name,
            checkpoint_bytes=ckpt.stat().st_size,
            vocabulary_bytes=vocab.stat().st_size,
            prepare=prep,
            fit=stats,
        )
        metrics["stored_bytes"] = (
            metrics["checkpoint_bytes"] + metrics["vocabulary_bytes"]
        )
        metrics["fit_seconds"] = prep["process_seconds"] + stats["checkpoint_seconds"]
        # Also allow both formats a generic archive of their saved artifacts.
        metrics["archived_bytes"] = sum(
            len(subprocess.check_output(["zstd", "-15qc", path]))
            for path in [ckpt, vocab]
        )
        if kind == "binary":
            j = json.loads(ckpt.with_suffix(".json").read_text())
            metrics["decoded_weight_bytes"] = j["weight_bits"] // 8
        else:
            j = json.loads(ckpt.with_suffix("").read_text())
            metrics["quantized_weights_and_scales_bytes"] = j[
                "weight_bytes_with_scales"
            ]
        variants = [("shared", str(MANIFEST), []), ("full", "full", [])]
        if kind == "binary":
            variants += [
                ("self", "full", ["selfonly=1"]),
                ("bypass", "full", ["bypass=1"]),
            ]
        for phase, windows, extra in variants:
            rows = out / (phase + ".tsv")
            cmd = [*scorer, f"contextwindows={windows}", f"windowloss={rows}", *extra]
            result = subprocess.check_output(cmd, env=env, text=True).split()
            metrics[phase] = float(result[1])
            measured = [
                (int(i), float(y))
                for i, y in (ln.split() for ln in rows.read_text().splitlines())
            ]
            expected = (
                list(map(int, MANIFEST.read_text().split()))
                if phase == "shared"
                else list(range(0, 3485 * 32, 32))
            )
            assert [i for i, _ in measured] == expected
            if kind == "E2M1":
                reference = j[
                    "window_losses" if phase == "shared" else "full_window_losses"
                ]
                error = max(
                    abs(y - z) for (_, y), z in zip(measured, reference, strict=True)
                )
                assert error < 1e-4
                metrics[phase + "_reference_max_error"] = error
        if kind == "binary":
            args = [*scorer, "contextprobe=1", "suffix=8"]
            metrics["swap"] = json.loads(
                subprocess.check_output(args, env=env, text=True)
            )
        measure_inference(scorer, out, metrics, env)
        print(
            tag,
            metrics["fit_seconds"],
            metrics["full"],
            metrics["us_per_byte"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--retime", action="store_true", help="verify and remeasure stored checkpoints"
    )
    p.add_argument("--budget", type=int, default=26000)
    p.add_argument("output", type=Path)
    p.add_argument("trainer", type=Path)
    p.add_argument("runs", nargs="*", help="case names, default all")
    args = p.parse_args()
    run(
        args.output.resolve(),
        str(args.trainer.resolve()),
        args.runs or list(CASES),
        args.budget,
        args.retime,
    )

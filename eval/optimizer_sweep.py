"""Reproduce the binary optimizer comparisons with identical data and evaluation."""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "rank": "opt=rank",
    "quota": "opt=quota",
    "keep": "opt=quota opt_keep=1",
    "balanced": "opt=balanced",
    "balanced2": "opt=balanced opt_balance=2",
    "kron": "opt=kron",
    "kron_balanced": "opt=kron_balanced",
    "polar16": "opt=polar opt_tile=16",
    "prox4": "opt=prox opt_prox=4",
    "prox16": "opt=prox opt_prox=16",
    "prox64": "opt=prox opt_prox=64",
    "radius1": "opt=radius opt_gain=1",
    "radius16": "opt=radius opt_gain=16",
    "frequency": "opt=frequency",
    "eggroll": "opt=eggroll pairs=8 stride=8",
    "eggroll32": "opt=eggroll pairs=32 stride=16",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="bt-opt-next/release/bintrain")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--histories", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--width", type=int, choices=[64, 128, 256, 512], default=256)
    parser.add_argument("--prefix", default="geometry")
    parser.add_argument("--workers", type=int, choices=[1, 2], default=2)
    options = parser.parse_args()
    if any(not (1 <= history <= min(options.width // 64, 32)) for history in options.histories):
        parser.error("history requires one packed word per order at this width")
    jobs = [(history, variant, seed) for history in options.histories
            for seed in options.seeds for variant in options.variants]
    cpus = sorted(os.sched_getaffinity(0))
    cpu_groups = [cpus[i * len(cpus) // options.workers:
                       (i + 1) * len(cpus) // options.workers]
                  for i in range(options.workers)]
    assert all(cpu_groups), "Each worker requires at least one available CPU"

    def worker(index):
        for history, variant, seed in jobs[index::options.workers]:
            name = f"{options.prefix}_{variant}_hist{history}_s{seed}"
            if options.width != 256:
                name += f"_d{options.width}"
            result_path = ROOT / "sw" / f"binwa_gate_{options.width}_{seed}_{name}.json"
            weights_path = result_path.with_suffix(".weights")
            assert not result_path.exists(), f"Run already exists: {result_path}"
            arguments = (
                "rule=gate wmul=1.5 r0=3e-3 dec=6 pinit=1 rb=0.1 ls=0.6 "
                f"hx=4 mh=1 d={options.width} layers=1 heads=8 vk=lookup "
                f"bsz={options.batch} steps={options.steps} ev=100 seed={seed} "
                f"eval=full ngram={history} buckets=8191 "
                f"threads={len(cpu_groups[index])} {VARIANTS[variant]}"
            )
            (ROOT / "sw").mkdir(exist_ok=True)
            (ROOT / "sw" / f"{name}.args").write_text(arguments + "\n")
            command = ["taskset", "-c", ",".join(map(str, cpu_groups[index])),
                       options.binary, *arguments.split(), "out=sw", f"name={name}"]
            with (ROOT / "sw" / f"{name}.log").open("w") as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            result = json.loads(result_path.read_text())
            assert result["done"] and weights_path.exists()
            output = subprocess.check_output(
                command + [f"load={weights_path}", "infer=1", "eval=sample",
                           "windows=eval/float-b128-windows.txt"], cwd=ROOT, text=True)
            result["paired_float_val"] = float(output.split()[1])
            result["optimizer_variant"] = variant
            result["history_order"] = history
            temporary = result_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(result, separators=(",", ":")) + "\n")
            temporary.replace(result_path)
            print(name, result["val"][-1], result["full_val"],
                  result["paired_float_val"], result["secs"], flush=True)

    with concurrent.futures.ThreadPoolExecutor(options.workers) as pool:
        list(pool.map(worker, range(options.workers)))


if __name__ == "__main__":
    main()

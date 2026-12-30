"""Rebuild the standalone prose panel from committed scores and inference files."""

from pathlib import Path
import json
import math
import statistics
from benchmark import PROMPTS
from results import ROOT, aggregate, recall
from prefix_probe import compare


def read(p):
    return json.loads(p.read_text())


def names(p):
    return sum(pair["correct"] == 2 for pair in read(p))


def sampled_names(path, arm):
    return {
        split: sum(
            all(row["matches"] for row in pair)
            for pair in read(path / f"{arm}-{split}-sampled.json")
        )
        for split in ("test", "confirm")
    }


def fact_results(path, arm):
    rows = read(path / f"{arm}-facts.json")
    single = [r for r in rows if r["id"].startswith("single-")]
    binding = [r for r in rows if r["id"].startswith("binding-")]
    assert len(single) == 12 and len(binding) == 48
    # With normal premise order owner 1 is the last mentioned character.
    recent = [r for r in binding if sum(map(int, r["id"].split("-")[-2:])) == 1]
    samples = read(path / f"{arm}-sampled-facts.json")
    assert len(samples) == len(single)
    assert len(recent) == 24
    return dict(
        single=sum(r["both"] for r in single),
        median_answer_probability=statistics.median(
            math.exp(-r["nll"][i]) for r in single for i in (0, 3)
        ),
        binding=sum(r["both"] for r in binding),
        recent=sum(r["both"] for r in recent),
        sampled=sum(all(r["matches"] for r in pair) for pair in samples),
    )


def update():
    site = ROOT.parents[1] / "web/context-results.json"
    rows = read(site)
    prior = {(r["label"], r["arm"]): r for r in rows if r.get("study") == "prose"}
    rows = [r for r in rows if r.get("study") != "prose"]
    studies = [
        ("word", "Two blocks · 6,400 updates", 892928),
        ("seven", "Seven blocks · 48 updates", 300001280),
        ("ranked-seven", "Seven blocks · 160 updates", 300001280),
        ("smooth-seven", "Seven blocks · 96 updates, soft targets", 300001280),
        (
            "coordinate-seven",
            "Seven blocks · 280 updates, one block per step",
            300001280,
        ),
    ]
    for folder, label, bits in studies:
        path = ROOT / folder
        for arm in ("learned", "frozen"):
            row = prior.get((label, arm.title()), {})
            checkpoint = path / (arm + (".bgz" if folder == "word" else ".bsz"))
            codec = (
                path / "pieces.bin"
                if folder == "coordinate-seven"
                else ROOT / "word/pieces.bin"
            )
            side = [codec]
            if bits == 300001280:
                side.append(
                    path / "contexts.bin"
                    if folder == "coordinate-seven"
                    else ROOT / "seven/contexts.bin"
                )
            row.update(
                study="prose",
                label=label,
                bits=bits,
                arm=arm.title(),
                checkpoint_bytes=checkpoint.stat().st_size,
                bytes=sum(p.stat().st_size for p in [checkpoint, *side]),
                prompts=PROMPTS,
                samples=read(path / f"{arm}-test.json")["samples"],
                recall=recall(path, arm)["both"],
            )
            for split in ("dev", "test", "confirm"):
                if (path / f"{arm}-{split}.json").exists():
                    row[split] = aggregate(
                        path, arm, split, "frozen" if arm == "learned" else None
                    )
            if folder == "coordinate-seven":
                metrics = read(path / f"{arm}-training.json")
                time = (path / f"{arm}-fit.txt").read_text().splitlines()[-1].split()
                audit = read(path / "projection-changes.json")
                perf = [
                    line.split()
                    for line in (path / f"{arm}-generation.txt")
                    .read_text()
                    .splitlines()
                ]
                row.update(
                    names=names(path / f"{arm}-names.json"),
                    updates=metrics["steps"][-1],
                    windows_per_update=metrics["batch"],
                    training_seconds=metrics["training_seconds"],
                    wall_seconds=float(time[0]),
                    peak_rss_kib=int(time[-1]),
                    generation_us_per_byte=statistics.median(
                        float(x[4]) * 1e6 / int(x[0]) for x in perf
                    ),
                    changed_projections=[
                        sum(layer[k] for layer in audit) if arm == "learned" else 0
                        for k in ("q", "k", "v", "ao", "m1", "m2")
                    ],
                )
            rows.append(row)
    prefix_rows = read(ROOT / "benchmark/prefix.json")
    specs = [
        ("name-seven", "Training-text name initialization", "fitted", "control"),
        ("verified-seven", "98 updates · mean replay loss", "mean", "frozen"),
        ("verified-seven", "98 updates · paired name margins", "paired", "frozen"),
        (
            "verified-seven",
            "98 updates · contrastive name training",
            "contrast",
            "frozen",
        ),
        (
            "verified-seven",
            "98 updates · capped contrastive updates",
            "capped",
            "frozen",
        ),
        (
            "verified-seven",
            "Capped updates · training-text selection",
            "selected",
            "frozen",
        ),
        (
            "verified-seven",
            "Selected updates · fitted attention query",
            "query",
            "frozen",
        ),
        ("verified-seven", "Selected updates · fitted query and MLP", "mlp", "frozen"),
        ("induction-seven", "Induction head and MLP", "body", "frozen"),
        ("induction-seven", "Induction · 98 end-to-end updates", "tuned", "stationary"),
        ("induction-seven", "Induction · exact flip budgets", "quota", "stationary"),
        (
            "induction-seven",
            "Induction · train last three blocks",
            "upper",
            "stationary",
        ),
        (
            "induction-seven",
            "Induction · conditional name retrieval",
            "conditional",
            "routedfrozen",
        ),
        ("induction-seven", "Induction · recent symbols", "recent", "routedfrozen"),
        (
            "induction-seven",
            "Induction · predecessor comparisons",
            "predecessor",
            "body",
        ),
        (
            "gpu-seven",
            "T4 GPU · 1,400 updates (2.87M tokens)",
            "learned",
            "frozen",
        ),
        (
            "gpu-t128",
            "T4 GPU · T=128 (356B) · 2,600 steps (5.32M tokens)",
            "learned",
            "frozen",
        ),
    ]
    files = ROOT / "coordinate-seven"
    selected = {"selected", "query", "mlp"}
    for folder, label, learned, control in specs:
        path = ROOT / folder
        for arm in (learned, control):
            checkpoint = path / f"{arm}.bmx"
            if (path / f"{arm}.blx").exists():
                checkpoint = path / f"{arm}.blx"
            result = {
                "study": "prose",
                "label": label,
                "arm": arm.title(),
                "bits": 300001280,
                "checkpoint_bytes": checkpoint.stat().st_size,
                "bytes": sum(
                    file.stat().st_size
                    for file in (
                        checkpoint,
                        files / "pieces.bin",
                        files / "contexts.bin",
                    )
                ),
                "prompts": PROMPTS,
                "samples": read(path / f"{arm}-test.json")["samples"],
                "names": names(path / f"{arm}-names.json"),
                "fresh_names": names(path / f"{arm}-fresh-names.json"),
                "recall": recall(path, arm)["both"],
            }
            for split in ("dev", "test", "confirm"):
                result[split] = aggregate(
                    path, arm, split, control if arm == learned else None
                )
            if folder == "verified-seven":
                schedule = (
                    "contrast-frozen"
                    if arm == control and learned in {"contrast", "capped", *selected}
                    else "capped" if arm in selected else arm
                )
                stats = read(path / f"{schedule}-training.json")
                wall, _, rss = (
                    (path / f"{schedule}-fit.txt").read_text().splitlines()[-1].split()
                )
                perf = [
                    line.split()
                    for line in (path / f"{arm}-generation.txt")
                    .read_text()
                    .splitlines()
                ]
                keys = ("q", "k", "v", "ao", "m1", "m2")
                changes = read(path / f"{arm}-changes.json") if arm != control else []
                result.update(
                    changed_projections=[
                        sum(block[key] for block in changes) for key in keys
                    ],
                    updates=stats["steps"][-1],
                    windows_per_update=stats["batch"],
                    training_seconds=stats["training_seconds"],
                    wall_seconds=float(wall),
                    peak_rss_kib=int(rss),
                    generation_us_per_byte=statistics.median(
                        float(x[4]) * 1e6 / int(x[0]) for x in perf
                    ),
                )
                if arm in selected:
                    stages = ["selected"] + ([arm] if arm != "selected" else [])
                    result["calibration_seconds"] = sum(
                        float(
                            (path / f"{stage}-fit.txt")
                            .read_text()
                            .splitlines()[-1]
                            .split()[0]
                        )
                        for stage in stages
                    )
                    result["wall_seconds"] += result["calibration_seconds"]
                    # The selector runs six scorers. The single-process RSS in
                    # its timing log does not measure their combined memory.
                    result["gradient_fit_peak_rss_kib"] = result.pop("peak_rss_kib")
                if learned == "mlp":
                    result["audit"] = aggregate(
                        path, arm, "audit", control if arm == learned else None
                    )
                    result["sampled_names"] = sampled_names(path, arm)
                if arm == "mlp":
                    result["ablate_copy"] = {
                        mode: dict(
                            audit=aggregate(path, mode, "audit"),
                            names=names(path / f"{mode}-names.json"),
                            fresh_names=names(path / f"{mode}-fresh-names.json"),
                        )
                        for mode in ("off", "on")
                    }
            if folder == "induction-seven":
                result["facts"] = fact_results(path, arm)
                result["prefix_probe"] = compare(
                    prefix_rows, path / f"{arm}-prefix.json"
                )
                result["induction_audit"] = aggregate(
                    path, arm, "audit", control if arm == learned else None
                )
                perf = (path / f"{arm}-generation.txt").read_text().splitlines()
                result["generation_us_per_byte"] = statistics.median(
                    float(x.split()[4]) * 1e6 / int(x.split()[0]) for x in perf
                )
                if arm in ("conditional", "routedfrozen", "recent"):
                    result["sampled_names"] = sampled_names(path, arm)
                    result["calibration_seconds"] = float(
                        (path / f"{arm}-fit.txt")
                        .read_text()
                        .splitlines()[-1]
                        .split()[0]
                    )
                if arm in ("tuned", "stationary", "quota", "upper"):
                    result["sampled_names"] = sampled_names(path, arm)
                    log = (path / f"{arm}-fit.txt").read_text().splitlines()
                    elapsed, _, rss = log[-1].split()
                    result.update(
                        training_seconds=read(path / f"{arm}-training.json")[
                            "training_seconds"
                        ],
                        updates=98,
                        windows_per_update=12,
                        wall_seconds=float(elapsed),
                        peak_rss_kib=int(rss),
                    )
                if arm == "tuned":
                    result["restored_signs"] = aggregate(path, "restore-all", "test")
                    result["retrieval_ablation"] = {
                        mode: dict(
                            test=aggregate(path, mode, "test", control),
                            names=names(path / f"{mode}-names.json"),
                        )
                        for mode in ("off", "tail")
                    }
                if arm == learned and arm in ("quota", "tuned", "upper"):
                    changes = read(path / f"{arm}-changes.json")
                    result["changed_projections"] = [
                        sum(layer[key] for layer in changes)
                        for key in ("q", "k", "v", "ao", "m1", "m2")
                    ]
            rows.append(result)
    path = ROOT / "binlm-v3"
    if (path / "learned-test.json").exists():
        packed = path / "model_packed.npz"
        tok_file = path / "tokenizer.json"
        ckpt_bytes = packed.stat().st_size if packed.exists() else 15_550_000
        tok_bytes = tok_file.stat().st_size if tok_file.exists() else 0
        fact_rows = read(path / "learned-facts.json")
        single_f = [r for r in fact_rows if r["id"].startswith("single-")]
        binding_f = [r for r in fact_rows if r["id"].startswith("binding-")]
        rows.append(
            {
                "study": "prose",
                "label": "BinLM-v3 · 121.6M 1-bit (15.5 MB packed, exact int)",
                "arm": "Learned",
                "bits": 121634816,
                "checkpoint_bytes": ckpt_bytes,
                "bytes": ckpt_bytes + tok_bytes,
                "dev": aggregate(path, "learned", "dev"),
                "test": aggregate(path, "learned", "test"),
                "confirm": aggregate(path, "learned", "confirm"),
                "names": names(path / "learned-names.json"),
                "fresh_names": names(path / "learned-fresh-names.json"),
                "facts": {
                    "single": sum(r["both"] for r in single_f),
                    "binding": sum(r["both"] for r in binding_f),
                },
                "samples": read(path / "learned-test.json")["samples"],
            }
        )
    path = ROOT / "binlm-v5"
    if (path / "learned-test.json").exists():
        summ = read(path / "summary.json") if (path / "summary.json").exists() else {}
        ckpt_bytes = int(summ.get("packed_bytes_npz", 46_010_000))
        fact_rows = read(path / "learned-facts.json")
        single_f = [r for r in fact_rows if r["id"].startswith("single-")]
        binding_f = [r for r in fact_rows if r["id"].startswith("binding-")]
        rows.append(
            {
                "study": "prose",
                "label": "BinLM-v5 · 180.4M 2-bit-plane (46.0 MB packed, exact int BMMA)",
                "arm": "Learned",
                "bits": int(summ.get("weights", 180355072)) * 2,
                "checkpoint_bytes": ckpt_bytes,
                "bytes": ckpt_bytes,
                "dev": aggregate(path, "learned", "dev"),
                "test": aggregate(path, "learned", "test"),
                "confirm": aggregate(path, "learned", "confirm"),
                "names": names(path / "learned-names.json"),
                "fresh_names": names(path / "learned-fresh-names.json"),
                "facts": {
                    "single": sum(r["both"] for r in single_f),
                    "binding": sum(r["both"] for r in binding_f),
                },
                "samples": read(path / "learned-test.json")["samples"],
            }
        )
    path = ROOT / "benchmark"
    gpt = prior["GPT-2 small", "Reference"]
    gpt.update(
        {split: aggregate(path, "gpt2", split) for split in ("dev", "test", "confirm")}
    )
    gpt["names"] = names(path / "gpt2-names.json")
    gpt["fresh_names"] = names(path / "gpt2-fresh-names.json")
    x = [r["nll"] for r in read(path / "gpt2-pairs.json")["losses"]]
    gpt["recall"] = sum(
        x[i] < x[i + 1] and x[i + 3] < x[i + 2] for i in range(0, len(x), 4)
    )
    gpt["audit"] = aggregate(path, "gpt2", "audit")
    gpt["sampled_names"] = sampled_names(path, "gpt2")
    gpt["facts"] = fact_results(path, "gpt2")
    gpt["prefix_probe"] = compare(prefix_rows, path / "gpt2-prefix.json")
    gpt["samples"] = read(path / "gpt2-test.json")["samples"]
    rows.append(gpt)
    site.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    update()

"""Paired references with the same final clause, evaluated in both directions."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

PAIRS = [
    (
        "Mia put her key in the {x} box. Later she needed her key. She opened the",
        " red",
        " blue",
    ),
    (
        "Ben named his new puppy {x}. The puppy ran away. Ben called out for",
        " Max",
        " Spot",
    ),
    (
        "Lily baked a {x} cake. Her father took a bite and tasted the",
        " lemon",
        " chocolate",
    ),
    (
        "Sam hid his coin under the {x}. When he came back, he looked under the",
        " bed",
        " table",
    ),
    (
        "Ava chose a {x} balloon at the fair. She walked home holding the",
        " green",
        " yellow",
    ),
    (
        "The children took a {x} to school. When they arrived, they got off the",
        " train",
        " bus",
    ),
    ("Tom brought his pet {x} to the vet. The vet asked to see the", " cat", " dog"),
    ("Noah filled the jug with {x}. He poured a glass of", " juice", " milk"),
    ("The garden was full of {x}. For a bouquet, Jo picked some", " roses", " tulips"),
    (
        "Zoe wore her {x} coat to school. It rained on the way home, soaking her",
        " black",
        " white",
    ),
    (
        "The girl packed a {x} for her lunch. At noon she took out her",
        " peach",
        " sandwich",
    ),
    ("Dad gave Ali a {x} for his birthday. Ali learned to play the", " drum", " flute"),
]


def evaluate(command, pairs=PAIRS):
    samples, prompts = [], []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pairs"
        for fmt, a, b in pairs:
            for word in (a, b):
                prompt = fmt.format(x=word.strip())
                prompts.append(prompt)
                for target in (a, b):
                    samples.append(prompt.encode().hex() + "\t" + target.encode().hex())
        path.write_text("\n".join(samples) + "\n")
        lines = subprocess.check_output(
            command + [f"passages={path}"], text=True
        ).splitlines()
        losses = [float(line.split()[0]) for line in lines]
        assert len(losses) == len(samples)
    results = []
    for i, (fmt, a, b) in enumerate(pairs):
        aa, ab, ba, bb = losses[4 * i : 4 * i + 4]
        results.append(
            dict(
                prompt=fmt,
                alternatives=[a, b],
                losses=[aa, ab, ba, bb],
                correct=int(aa < ab) + int(bb < ba),
                interaction=ab + ba - aa - bb,
            )
        )
    continuations = [
        subprocess.check_output(
            command
            + [
                f"prompt={p}",
                "generate=160",
                "sample_seed=42",
                "temperature=0.8",
                "top_p=0.92",
            ]
        ).decode(errors="replace")
        for p in prompts[:2]
    ]
    return dict(pairs=results, continuations=continuations)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("command", nargs="+")
    a = p.parse_args()
    a.output.write_text(json.dumps(evaluate(a.command), indent=2))

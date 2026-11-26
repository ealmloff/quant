"""Score the Rust decoder on the same UTF-8 targets and prompts as GPT-2."""

import argparse
import json
import subprocess
from pathlib import Path

from benchmark import PROMPTS


def score(binary, settings, rows, output, generate, tokens=None):
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        passages = Path(tmp) / "passages"
        passages.write_text(
            "".join(
                r["prompt"].encode().hex() + "\t" + r["target"].encode().hex() + "\n"
                for r in rows
            )
        )
        command = [str(binary), *settings]
        raw = subprocess.check_output(command + [f"passages={passages}"], text=True)
    losses = []
    for row, line in zip(rows, raw.splitlines(), strict=True):
        nll, n = line.split()
        assert int(n) == len(row["target"].encode())
        losses.append(dict(id=row["id"], nll=float(nll), bytes=int(n)))
    samples = []
    if generate:
        for prompt in PROMPTS:
            raw = subprocess.check_output(
                command
                + [
                    f"prompt={prompt}",
                    (
                        f"max_new_tokens={tokens}"
                        if tokens is not None
                        else "generate=360"
                    ),
                    "sample_seed=42",
                    "temperature=0.8",
                    "top_p=0.92",
                ]
            )
            samples.append(raw.decode(errors="replace").rstrip("\n"))
    output.write_text(json.dumps(dict(losses=losses, samples=samples)))
    for domain in ["stories", "wiki"]:
        sub = [x for x, row in zip(losses, rows) if row["domain"] == domain]
        if sub:
            print(domain, sum(x["nll"] for x in sub) / sum(x["bytes"] for x in sub))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generate", action="store_true")
    p.add_argument(
        "--tokens", type=int, help="Number of generated model symbols per prompt"
    )
    p.add_argument("binary", type=Path)
    p.add_argument("passages", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("settings", nargs="+")
    a = p.parse_args()
    score(
        a.binary,
        a.settings,
        json.loads(a.passages.read_text()),
        a.output,
        a.generate,
        a.tokens,
    )

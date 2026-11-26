"""Free-run both assignments of each held-out name pair under a common seed."""

import argparse
import json
from pathlib import Path
import re
import subprocess
from names import examples


def sample(rows, generate):
    pairs = []
    for i in range(0, len(rows), 4):
        pair = []
        for row in (rows[i], rows[i + 3]):
            suffix = generate(row["prompt"])
            pair.append(
                dict(
                    id=row["id"],
                    prompt=row["prompt"],
                    target=row["target"],
                    continuation=suffix,
                    matches=bool(re.match(re.escape(row["target"]) + r"\b", suffix)),
                )
            )
        pairs.append(pair)
    return pairs


def generate_pairs(rows, gpt2, command):
    if gpt2:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(2)
        tok = AutoTokenizer.from_pretrained(gpt2)
        model = AutoModelForCausalLM.from_pretrained(gpt2).eval()

        @torch.inference_mode()
        def generate(prompt):
            torch.manual_seed(42)
            prefix = tok(prompt, return_tensors="pt")
            ids = model.generate(
                **prefix,
                max_new_tokens=16,
                do_sample=True,
                temperature=0.8,
                top_p=0.92,
                top_k=0,
                pad_token_id=tok.eos_token_id,
            )
            return tok.decode(
                ids[0, prefix.input_ids.shape[1] :], skip_special_tokens=True
            )

    else:

        def generate(prompt):
            out = subprocess.check_output(
                [
                    *command,
                    f"prompt={prompt}",
                    "sample_seed=42",
                    "max_new_tokens=16",
                    "temperature=.8",
                    "top_p=.92",
                ]
            ).decode(errors="replace")
            assert out.startswith(prompt)
            return out[len(prompt) :].removesuffix("\n")

    return sample(rows, generate)


def main(args):
    pairs = generate_pairs(examples(args.manifest), args.gpt2, args.command)
    args.output.write_text(json.dumps(pairs, indent=2) + "\n")
    print(
        sum(all(r["matches"] for r in pair) for pair in pairs),
        "/",
        len(pairs),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpt2", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("command", nargs="*")
    main(p.parse_args())

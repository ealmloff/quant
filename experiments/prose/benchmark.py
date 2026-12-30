"""Select fixed raw English passages and compare canonical-token NLL per UTF-8 byte."""

import argparse
import hashlib
import json
import random
from pathlib import Path

PROMPTS = [
    "Mia put the key in the blue box. When she came back,",
    "On his way home, Ben found a bird that could not fly.",
    "Lily wanted to bake a cake for her father, but",
    "The train stopped just outside the station because",
    "A solar eclipse occurs when",
    "After the storm, the volunteers arrived at the library to",
]


def passages(data, split, count, *, excluded=(), seed=1701):
    import pyarrow.parquet as pq

    stories = (data / "stories-valid.txt").read_text().split("<|endoftext|>")[1:-1]
    wiki_file = "validation" if split == "dev" else "test"
    wiki = pq.read_table(data / f"wiki-{wiki_file}.parquet")["text"].to_pylist()
    rows = []
    for domain, paragraphs in [("stories", stories), ("wiki", wiki)]:
        candidates = {}
        for text in paragraphs:
            text = text.strip()
            if len(text) < 420:
                continue
            digest = hashlib.sha256(text.encode()).hexdigest()
            if digest in excluded:
                continue
            if domain == "stories" and (int(digest, 16) % 2 == 0) != (split == "dev"):
                continue
            boundary = text.find(" ", 64, 128)
            end = text.rfind(" ", boundary + 256, boundary + 385)
            if end != -1 and boundary != -1:
                candidates[digest] = (text[:boundary], text[boundary:end])
        pool = sorted(candidates)
        random.Random(seed).shuffle(pool)
        assert len(pool) >= count
        for digest in pool[:count]:
            prefix, suffix = candidates[digest]
            rows.append(dict(domain=domain, id=digest, prompt=prefix, target=suffix))
    return rows


def reference(model_dir, rows, generate):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(model_dir).eval()
    tok = AutoTokenizer.from_pretrained(model_dir)
    losses = []
    with torch.inference_mode():
        for row in rows:
            prompt = tok.encode(row["prompt"])
            target = tok.encode(row["target"])
            ids = prompt + target
            logits = model(torch.tensor([ids[:-1]]), use_cache=False).logits[0]
            nll = torch.nn.functional.cross_entropy(
                logits[len(prompt) - 1 :], torch.tensor(target), reduction="sum"
            ).item()
            losses.append(
                dict(id=row["id"], nll=nll, bytes=len(row["target"].encode()))
            )
        samples = []
        if generate:
            for prompt in PROMPTS:
                torch.manual_seed(42)
                prefix = tok(prompt, return_tensors="pt")
                ids = model.generate(
                    **prefix,
                    max_new_tokens=96,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.92,
                    top_k=0,
                    pad_token_id=tok.eos_token_id,
                )
                samples.append(tok.decode(ids[0], skip_special_tokens=True))
    return dict(losses=losses, samples=samples)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reference", type=Path)
    extra = p.add_mutually_exclusive_group()
    extra.add_argument(
        "--confirm",
        action="store_true",
        help="Use fresh passages excluding the committed development and test manifests",
    )
    extra.add_argument(
        "--audit",
        action="store_true",
        help="Exclude development, test and confirmation before sampling 128 additional passages per domain",
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    excluded = set()
    if args.confirm or args.audit:
        for split in ("dev", "test", "confirm") if args.audit else ("dev", "test"):
            manifest = Path(__file__).with_name("benchmark") / f"{split}.json"
            excluded.update(row["id"] for row in json.loads(manifest.read_text()))
    for split, n in (
        [("audit", 128)]
        if args.audit
        else [("confirm", 128)] if args.confirm else [("dev", 24), ("test", 128)]
    ):
        rows = passages(
            args.data,
            split,
            n,
            excluded=excluded,
            seed=91753 if args.audit else 53681 if args.confirm else 1701,
        )
        (args.out / f"{split}.json").write_text(json.dumps(rows))
        if args.reference:
            result = reference(args.reference, rows, split == "test")
            for domain in ["stories", "wiki"]:
                losses = [
                    r
                    for r, row in zip(result["losses"], rows)
                    if row["domain"] == domain
                ]
                print(
                    split,
                    domain,
                    sum(r["nll"] for r in losses) / sum(r["bytes"] for r in losses),
                    flush=True,
                )
            (args.out / f"gpt2-{split}.json").write_text(json.dumps(result))

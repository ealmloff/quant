"""Score single facts and counterbalanced two-owner fact swaps on short prompts."""

import argparse
import json
from pathlib import Path
import tempfile

from benchmark import reference
from score import score
from sample_names import generate_pairs


# Each template supplies the same question after either assignment.
SINGLE = [
    ("Ana bought a {x} for lunch. At noon she ate the", "pear", "plum"),
    ("The sign said {x}. Jo read the sign aloud and said", "stop", "go"),
    ("Nina wore a {x} hat. Her friend asked if it was", "pink", "brown"),
    ("Max filled his cup with {x}. He took a sip of the", "tea", "coffee"),
    ("A {x} lived in the pond. In the water Sam saw the", "frog", "fish"),
    ("Beth painted the shed {x}. The new color was", "green", "white"),
    ("Joe brought a {x} to music class. He began to play the", "harp", "horn"),
    ("The ticket said {x}. The passenger read her destination as", "Paris", "London"),
    ("Aunt May planted {x} in the garden. This summer she picked the", "peas", "beans"),
    ("The pirate buried {x} in the sand. Under the sand lay the", "gold", "silver"),
    ("The shop sold {x} today. On the shelf there was fresh", "bread", "cheese"),
    ("The dog hid a {x} under the rug. Under the rug was the", "bone", "stick"),
]

# Each assignment contains both candidate words exactly once. Cross the
# queried owner with the order of the two premises to balance recency.
BINDING = [
    ("ate", "had eaten", "bread", "rice"),
    ("drank", "had drunk", "tea", "milk"),
    ("wore", "was wearing", "boots", "sandals"),
    ("bought", "paid for", "butter", "honey"),
    ("picked", "had picked", "apples", "pears"),
    ("ordered", "was served", "soup", "salad"),
    ("packed", "had packed", "socks", "shoes"),
    ("studied", "was studying", "math", "art"),
    ("planted", "was growing", "corn", "beans"),
    ("collected", "had collected", "coins", "stamps"),
    ("chose", "had chosen", "red", "blue"),
    ("spoke", "could speak", "French", "Spanish"),
]


def pairs():
    for idx, (fmt, a, b) in enumerate(SINGLE):
        yield f"single-{idx}", [fmt.format(x=t) for t in (a, b)], [a, b]
    for idx, (verb, question, a, b) in enumerate(BINDING):
        for reversed_order in (False, True):
            for owner in range(2):
                prompts = []
                for answers in ((a, b), (b, a)):
                    facts = [
                        f"{name} {verb} {item}."
                        for name, item in zip(("Mia", "Ben"), answers)
                    ]
                    if reversed_order:
                        facts.reverse()
                    prompts.append(
                        " ".join(facts) + f" {('Mia','Ben')[owner]} {question}"
                    )
                yield f"binding-{idx}-{int(reversed_order)}-{owner}", prompts, (
                    [a, b] if owner == 0 else [b, a]
                )


def run(args):
    examples = list(pairs())
    rows = [
        dict(id=tag, domain="facts", prompt=p, target=" " + t)
        for tag, prompts, answers in examples
        for p in prompts
        for t in answers
    ]
    if args.sample:
        # Sample only the 12 single-fact pairs. The two-owner cases are ranked.
        single = [row for row in rows if row["id"].startswith("single")]
        generated = generate_pairs(single, args.gpt2, args.command)
        args.output.write_text(json.dumps(generated, indent=2) + "\n")
        print(
            sum(all(r["matches"] for r in pair) for pair in generated),
            "/",
            len(generated),
            flush=True,
        )
        return
    if args.gpt2:
        losses = reference(args.gpt2, rows, False)["losses"]
    else:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "scores"
            score(args.command[0], args.command[1:], rows, out, False)
            losses = json.loads(out.read_text())["losses"]
    results = []
    for i, (tag, prompts, answers) in enumerate(examples):
        nll = [x["nll"] for x in losses[4 * i : 4 * i + 4]]
        results.append(
            dict(
                id=tag,
                prompts=prompts,
                answers=answers,
                nll=nll,
                both=nll[0] < nll[1] and nll[3] < nll[2],
            )
        )
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    for category in ("single", "binding"):
        part = [r for r in results if r["id"].startswith(category)]
        print(category, sum(r["both"] for r in part), "/", len(part), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpt2", type=Path)
    p.add_argument("--sample", action="store_true")
    p.add_argument("output", type=Path)
    p.add_argument("command", nargs="*")
    run(p.parse_args())

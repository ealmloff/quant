"""Set the strong name-retrieval head bank to always select or never contribute."""

import argparse
from pathlib import Path
from fit_name_attention import Block, projections


def ablate(initial, mode, output):
    raw = bytearray(initial.read_bytes())
    header, groups = projections(raw)
    assert list(map(int, header.split()[:5])) == [2048, 7, 32, 1, 32]
    retrieve = Block(raw, groups[1], 2048)
    # Heads 16..24 share this bank. Zero values remove the bank's
    # contribution even when every causal key happens to contain a name.
    for row in range(1024, 1536):
        if mode == "off":
            retrieve.const("v", row, False)
        else:
            retrieve.const("q", row, True)
    output.write_bytes(raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("initial", type=Path)
    p.add_argument("mode", choices=("on", "off"))
    p.add_argument("output", type=Path)
    a = p.parse_args()
    ablate(a.initial, a.mode, a.output)

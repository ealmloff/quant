"""Isolate learned late blocks and the frozen induction model's name retrieval."""

import argparse
from pathlib import Path

from fit_name_attention import Block, projections


def write_ablations(frozen, learned, tail, off):
    control = bytearray(frozen.read_bytes())
    tuned = learned.read_bytes()
    header, groups = projections(control)
    assert header == projections(tuned)[0]
    width = int(header.split()[0])
    assert len(groups) == 7 and width == 2048
    # Restore all weights, thresholds and attention offsets through block four.
    start = groups[4]["q"].start - 8
    tail.write_bytes(control[:start] + tuned[start:])

    retrieval = Block(control, groups[3], width)
    assert (retrieval.thresholds[7 * width : 8 * width] < -width).all()
    retrieval.thresholds[4 * width : 5 * width] = -width - 1
    off.write_bytes(control)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("frozen", "learned", "tail", "off"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    write_ablations(args.frozen, args.learned, args.tail, args.off)

"""Count sign differences by projection and block in two ordinary checkpoints."""

import argparse
import json
from pathlib import Path

from restore_body import projections


def differences(learned, frozen):
    trained = learned.read_bytes()
    initial = frozen.read_bytes()
    header, groups = projections(trained)
    assert header == projections(initial)[0]
    return [
        {
            name: (
                int.from_bytes(trained[span], "little")
                ^ int.from_bytes(initial[span], "little")
            ).bit_count()
            for name, span in group.items()
        }
        for group in groups
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("learned", "frozen", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(differences(a.learned, a.frozen), indent=2) + "\n")

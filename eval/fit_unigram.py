"""Fit a lossless byte-preserving unigram tokenizer on the training split."""
import argparse
import os
from pathlib import Path
import re
import struct
import tempfile
import sentencepiece as sp


def fit(data, size, path, words=False):
    # Map each byte, including whitespace, to its own non-space symbol.
    # Training lines only limit the size of the segmentation lattice.
    with tempfile.TemporaryDirectory() as root:
        train = Path(root, "train")
        units = (re.findall(rb" ?[A-Za-z]+| ?[0-9]+| ?[^A-Za-z0-9\s]+|\s",data)
                 if words else [data[i:i+512] for i in range(0,len(data),512)])
        assert b"".join(units) == data
        train.write_text("\n".join("".join(chr(0x4000 + b) for b in unit) for unit in units))
        prefix = str(Path(root, "sp"))
        sp.SentencePieceTrainer.train(input=str(train), model_prefix=prefix,
            model_type="unigram", vocab_size=size + 1, unk_id=0, bos_id=-1,
            eos_id=-1, pad_id=-1, normalization_rule_name="identity",
            split_by_whitespace=False, split_by_unicode_script=False,
            add_dummy_prefix=False, remove_extra_whitespaces=False,
            character_coverage=1., num_threads=1, max_sentencepiece_length=24,
            hard_vocab_limit=False, minloglevel=2)
        tokenizer = sp.SentencePieceProcessor(model_file=prefix + ".model")
        pieces = sorted((bytes(ord(c)-0x4000 for c in tokenizer.id_to_piece(i)),
                         tokenizer.get_score(i)) for i in range(1, tokenizer.vocab_size()))
        out = bytearray(b"UNI2")
        prev = b""
        for word, score in pieces:
            common = len(os.path.commonprefix((prev, word)))
            out.extend(struct.pack("<BBh", common, len(word)-common, round(score*256)))
            out.extend(word[common:])
            prev = word
        path.write_bytes(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("size", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--words", action="store_true")
    args = p.parse_args()
    text = Path("input.txt").read_bytes()
    fit(text[:len(text)*9//10], args.size, args.out,args.words)

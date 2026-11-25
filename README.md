# Binary gates

Experimental character-level transformers with binary weights, binary activations, and binary residual streams. The Rust trainer uses packed XOR/popcount forward passes, integer thresholds, integer backward signals, and integer weight-flip votes. Cross-entropy and sampling use floating point.

## Run the dashboard

```sh
python3 server.py 8765
```

Open port 8765. The dashboard refreshes automatically from experiment JSON in `sw/`, `diag/`, and `runs/`. The float storage selector assumes the chosen number of bits per weight while retaining measured float32 losses.

## Train a binary model

Run from the repository root on an x86-64 CPU with AVX2 and POPCNT and a current stable Rust toolchain. Depth, attention heads, and MLP expansion are compile-time settings. Width, batch size, gate, and optimizer settings are command-line arguments. Use a distinct Cargo target directory when keeping multiple architecture builds.

```sh
BMH=1 BL=1 BH=8 RUSTFLAGS="-C target-cpu=native" \
  cargo build --release --manifest-path bintrain/Cargo.toml
mkdir -p sw
args="rule=gate wmul=1.5 r0=3e-3 dec=6 pinit=1 rb=0.1 ls=0.6 hx=4 mh=1 d=256 layers=1 heads=8 bsz=128 steps=3200 threads=8"
printf "%s\n" "$args" > sw/example.args
./bintrain/target/release/bintrain $args out=sw name=example
```

The `.args` file supplies architecture metadata to the dashboard. `layers`, `heads`, and `mh` must match the compile-time values. Width must be a multiple of 64. The head width must divide 64 and be at most 64. Context length is 32 characters. Each run reserves the final tenth of the corpus for validation.

## Float comparison

Install PyTorch in a Python environment. The experiments used CPU PyTorch 2.14.1.

```sh
NL=4 BS=128 OMP_NUM_THREADS=1 RUNS=diag/floatL4_128_b128 \
  python3 train.py float sum 0 3200 128
```

Stored experiment curves and settings are included. Model checkpoints are currently unavailable. `bintrain-fast/` and `bintrain-pw/` preserve earlier trainer variants.

## Corpus

`input.txt` is the Tiny Shakespeare character corpus used by the experiments, distributed by Andrej Karpathy in [char-rnn](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt).

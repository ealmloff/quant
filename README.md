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

Stored experiment curves and settings are included. `bintrain-fast/` and `bintrain-pw/` preserve earlier trainer variants.

The dashboard's weight-budget table compares completed 3,200-step runs at batch 128 (13,107,200 training characters). Each cell selects the lowest loss among scored checkpoints that fit the column's assumptions and the row's byte cap. Float32 reference models are charged four bits per matrix or embedding weight by default. Both families exclude biases and other auxiliary parameters from weight size. The unquantized float models and binary checkpoints use different default validation samplers. The table evaluates both on the float sampler's 1,280 windows, scoring all 32 next-character targets in each window. Older binaries without shared-window scores are excluded. These are observed minima within the tested configurations.

To reproduce the binary score, use the compiled architecture and arguments for the saved run:

```sh
./bintrain/target/release/bintrain $args load=sw/binwa_gate_256_0_example.weights \
  infer=1 eval=sample windows=eval/float-b128-windows.txt
```

Offsets index the final tenth of the corpus. They are the ten consecutive batches of 128 drawn by the float trainer with `torch.Generator().manual_seed(1234)`. The timing printed by this command still uses the trainer's ordinary inference sampler.

At a 2,004,608-byte weight cap, the best scored binary checkpoint gives 1.656 on those windows, while the 1,589,504-byte float reference gives 1.596 under the four-bit storage assumption. At a 401,536-byte cap, binary gives 1.709 using 238,208 bytes with zero blocks, and float gives 1.629 using the full cap. These are one-seed results. An exact-byte binary ablation at width 512 and seven-character histories allocated 2,004,608 bytes each to zero and one block by adjusting hash-table capacity. It gave 1.803 and 1.818, respectively. Both were worse than the four-character configurations.

## SIMD kernels and training signals

At batch sizes of 128 and above, the default `vk=lookup` kernel groups four token activations into a four-bit index. For each row it computes the 16 possible signed sums once and uses `fearless_simd` byte shuffles to update 32 weight votes at a time. It widens the partial sums before they can overflow. `vk=avx2` selects the AVX2 vote kernel used by default for smaller batches, and `vk=planes` evaluates the integer signals as signed bit planes. Dense forward layers also use `fearless_simd` to pack threshold decisions and backward windows. The trainer still requires x86-64 with AVX2 and POPCNT. [fearless_simd documentation](https://docs.rs/fearless_simd/1.3.0/fearless_simd/)

`exact=4` experiments with local bit-flip differences across a residual gate. `margin=1` weights attention votes according to whether changing a value or selecting a token would change the majority. Both are opt-in. `lags=0,0,1,2` divides the input words between current and earlier characters. `ngram=4 buckets=8191` uses three sets of learned packed words indexed by the most recent two, three and four characters. Input histories begin at the left edge of each 32-character sequence. The dashboard counts the memory these additional embeddings use.

## Saved models and inference measurements

Set `BL=0` at compile time to train the causal embeddings and vocabulary readout without any transformer blocks. At width 256, batch 64 and 600 updates, the four-character models with one block scored 1.770 and 1.765 nats per character on the full validation split across two seeds. Removing the block gave 1.767 and 1.761. At width 512 and the same budget, full-validation loss with and without the block differed by at most 0.011 across two seeds. At batch 128 and 3,200 updates, the width-256 runs gave 1.702 with one block and 1.704 with zero. At width 1024 the corresponding losses were 1.645 and 1.703. These longer runs have one seed per configuration. Their four-character embeddings and readouts grew with the width. The width-1024 model used 2.00 MB of packed weights with the block and 0.96 MB without it.

Use `contextprobe=1 load=...` to score the next character of each eligible non-overlapping validation window, then rescore the same target with four random donor contexts ending in the same four characters. Donors are sampled with replacement and exclude windows touching the original window or target. `suffix=1` preserves only the final character. The probe reports paired loss differences, approximate 95% intervals clustered by 1,024-character stretches of the validation text, how often swapping the context changes any logit, and how often a head selects no key at the original prediction position. The dashboard shows both suffix lengths. These intervals describe text sampling within one checkpoint. Seed-to-seed variation is separate.

`attfallback=1` makes a head that would otherwise select no key retrieve its highest-scoring causal key. Ties select the most recent key. The default empty head emits all one bits. `localcode=N` adds an auxiliary Hamming loss to Q and the MLP hidden activations for predicting a fixed binary code for the next character, and to K and V for encoding the current character. The default is zero.

Completed training runs write a `.weights` file alongside the JSON. It holds the packed weights, integer thresholds, biases and architecture signature. Reload it with the same corpus vocabulary, compiled architecture and forward settings. `infer` sets the number of 32-character sequences timed on a single thread. `eval=full` separately scores non-overlapping windows across the validation split. Passing that same option during training records the final full-split score in the run JSON. Reloading weights for additional training starts fresh vote counters and a new learning schedule.

```sh
./bintrain/target/release/bintrain $args \
  load=sw/binwa_gate_256_0_example.weights infer=1200 eval=full
NL=1 NH=8 REPS=1200 taskset -c 0 python3 benchf.py 256 1
```

Both timers include the vocabulary logits at every position. Older Rust results with the `us_tok` field only timed the stream through the final block. Current results use `logits_us_tok`. These are prefill timings. The float benchmark uses PyTorch float32 and samples the same validation contexts as Rust at batch one.

## Corpus

`input.txt` is the Tiny Shakespeare character corpus used by the experiments, distributed by Andrej Karpathy in [char-rnn](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt).

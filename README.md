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

At a 2,004,608-byte weight cap, the best scored binary checkpoint gives 1.656 on those windows, while the 1,589,504-byte float reference gives 1.596 under the four-bit storage assumption. At a 401,536-byte cap, the 303,744-byte factored optimizer runs give 1.698 and 1.694 across two seeds. Float gives 1.629 using the full cap. At 238,208 bytes the zero-block binary model gives 1.709 and the best float reference that fits gives 1.682. The float references use one seed. An exact-byte binary ablation at width 512 and seven-character histories allocated 2,004,608 bytes each to zero and one block by adjusting hash-table capacity. It gave 1.803 and 1.818, respectively. Both were worse than the four-character configurations.

## Deriving binary updates from floating-point optimizers

Muon chooses a matrix-aware steepest-descent direction. SOAP applies Adam in the eigenbasis of accumulated gradient Gram matrices. More recent adaptive Muon work separates matrix geometry from stochastic noise adaptation. These supply objectives and metrics for a discrete optimizer. Their floating-point convergence results depend on assumptions that have not been established for this trainer's hard thresholds and approximate backward signal. [Muon](https://kellerjordan.github.io/posts/muon/) · [SOAP](https://arxiv.org/abs/2409.11321) · [Scion](https://proceedings.mlr.press/v267/pethick25a.html) · [NAMO, February 2026](https://arxiv.org/abs/2602.17080) · [DGA-Muon, October 2026](https://arxiv.org/abs/2610.06578)

### The feasible update

For binary weights \(W\), a binary flip mask \(F\), and a gradient or momentum estimate \(M\),

\[
W^+=W\odot(1-2F),\qquad \Delta W=-2W\odot F,
\qquad \langle M,\Delta W\rangle=-2\langle W\odot M,F\rangle.
\]

With only a Hamming budget \(\sum F\le k\), the exact linear oracle selects the largest positive entries of \(W\odot M\). This explains our existing magnitude-ranked vote rule. `opt=quota` implements the exact cap with deterministic ties. The older `opt=rank` estimates a threshold from every eighth entry of large tensors and can exceed its nominal cap when scores tie.

### A discrete proximal step

Let \(w,m,f\) denote vectorized matrices and \(D_w=\operatorname{diag}(w)\). A positive-definite metric \(H\) gives

\[
\min_{f\in\{0,1\}^N,\;\mathbf1^Tf\le k}
 -2(w\odot m)^Tf+\frac{2}{\eta}f^TD_wHD_wf.
\]

For diagonal \(H=\operatorname{diag}(h)\), use \(f_i^2=f_i\). The optimal mask takes the largest positive values of

\[
s_i=w_im_i-h_i/\eta.
\]

This is also obtained by projecting \(w-\eta H^{-1}m\) onto binary weights in the \(H\)-weighted distance. A diagonal Adam metric uses \(h_i=\sqrt{v_i}+\epsilon\). A fixed bit flip has magnitude two, so its cost must pass a threshold even when its direction agrees with descent. Ranking \(w_im_i/h_i\) at fixed \(k\) instead projects the preconditioned direction in Euclidean distance with an adaptive threshold. That is a separate experiment, `opt=kron`.

For Shampoo's metric, let \(L=\operatorname{EMA}(GG^T)\) and \(R=\operatorname{EMA}(G^TG)\). The original inverse-fourth-root direction is \(L^{-1/4}MR^{-1/4}\), corresponding to \(H=R^{1/4}\otimes L^{1/4}\). Full Gram matrices introduce interactions between flip decisions through \(D_wHD_w\), yielding a binary quadratic optimization problem. The initial implementation keeps only the diagonal factors, with row and column mean-square gradient EMAs \(\ell_i,r_j\) and \(h_{ij}=\ell_i^{1/4}r_j^{1/4}\). Dimension-dependent constants are absorbed into the learning rate. `opt=prox opt_prox=c` ranks \(W_{ij}M_{ij}-c h_{ij}\). It approximates a diagonal Shampoo metric. SOAP's rotating-basis covariance tracking remains a further extension.

The implementation recovers fresh batch gradients before resetting any momentum. Its EMA uses integer shifts and its fourth roots use integer square roots twice. Small moments therefore have coarse resolution. Momentum is the existing unnormalized decayed vote sum. `opt_prox` absorbs that scale, and moments have no bias correction. State adds eight bytes per row and per column of each selected tensor to the existing four-byte-per-weight vote buffer. Scratch directions and selection lists also consume memory. These counts exclude model replicas, backward buffers, thresholds and other trainer allocations.

For a frozen SOAP basis \(U=Q_R\otimes Q_L\), let \(h_a=\sqrt{v_a}+\epsilon\) in the rotated gradient coordinates. The corresponding metric in bit coordinates is \(H=U\operatorname{diag}(h)U^T\). After selecting a mask with support \(S\), the marginal *predicted reduction* for one additional bit is

\[
2w_i m_i-\frac{2}{\eta}\left(H_{ii}+2w_i\sum_{j\in S}H_{ij}w_j\right).
\]

This supplies an incremental selection rule and explains why independent flip scores can miss a useful joint move. For instance, choose \(w=(1,1)\), \(m=(0.6,0.6)\), \(\eta=1\), and a metric with diagonal entries 1 and both off-diagonals −0.8. Flipping either bit alone increases the quadratic proxy by 0.8. Flipping both decreases it by 1.6. The metric has positive eigenvalues 0.2 and 1.8. Even greedy selection from an empty mask misses this move. An experiment with two-coordinate blocks could enumerate all four local masks before allocating the global budget. The result above is exact for the chosen quadratic proxy. Whether gradient covariance approximates true paired loss changes across hard gates remains unmeasured.

### A binary operator-norm trust region

Muon's continuous spectral-norm oracle has direction \(-UV^T\), where \(M=U\Sigma V^T\). Applying a binary mask to this direction generally destroys its orthogonality. An actual binary update can instead be constrained directly. If each row has at most \(r\) flips and each column at most \(c\),

\[
\|\Delta W\|_2\le\sqrt{\|\Delta W\|_1\|\Delta W\|_\infty}
\le 2\sqrt{rc}.
\]

`opt=balanced` maximizes the linear scores approximately under both degree caps and the total flip cap. It greedily selects from the best \(16k\) candidates. The row cap is \(\lceil k/n_{rows}\rceil\), and the column cap is \(\lceil k/n_{cols}\rceil\). `opt_balance=2` doubles both. This sufficient spectral bound holds for the selected mask. The greedy shortlist can leave budget unused and does not solve the capacitated matching problem exactly. `opt=kron_balanced` combines the degree caps with factored scores. Threshold nonlinearities still prevent translating a preactivation norm bound directly into a loss bound.

`opt=polar opt_tile=16` provides a comparison using Muon's five-step polynomial in Q15 integer arithmetic on 16-by-16 tiles. It ranks sign-compatible transformed scores and checks the original momentum sign. Independent tiles approximate a blockwise polar direction. They discard cross-tile matrix geometry. They also add CPU overhead, and the selected mask has no orthogonality guarantee. Tests compare the fixed-point polynomial with a floating-point reference and cover very small integer gradients, zero tiles and extreme values.

### What survives projection

NAMO motivates adapting update magnitude to gradient noise. A single positive scalar multiplying every score in a tensor leaves a fixed top-\(k\) mask identical. For binary training that scalar must affect the flip budget, a proximal threshold, or flip probabilities to change learning. Coordinate or neuron-wise scaling can change the chosen bits. DGA-Muon additionally motivates estimating this scaling from raw gradients separately from the polar transform. These observations follow from the binary constraint and narrow which float-optimizer mechanisms can affect this trainer. [NAMO](https://arxiv.org/abs/2602.17080) · [DGA-Muon](https://arxiv.org/abs/2610.06578)

For NAMO's scalar, write \(\alpha_t=\|\hat M_t\|_F/\sqrt{\hat v_t}\), where \(v_t\) averages squared batch gradient norms and hats denote bias correction. A mask with \(k\) flips has exactly \(\|\Delta W\|_F^2=4k\). Hence multiplying a desired step norm by \(\alpha_t\) scales the Hamming budget by **its square**. `opt=radius` sets \(k_t=\operatorname{round}(k_{\max}\min(1, g\alpha_t^2))\), then solves the ordinary top-positive-gain oracle. `opt_gain` sets \(g\). The experiment uses persistent integer momentum, matched decay for both moments, and three fixed-size integer statistics per tensor. Zero estimated energy gives zero flips. `opt=quota opt_keep=1` controls for persistent momentum. A scalar-radius test uses the exact bit-space norm identity without paying for matrix orthogonalization. The radius controls feasible motion even if fewer than \(k_t\) flips have positive score.

Muon² estimates second moments of raw gradients before the polar transform. AdaMuon estimates them on the orthogonalized direction. The order matters for binary training too. With elementwise preconditioner \(P\), projecting \(\mathrm{polar}(P\odot M)\) and projecting \(P\odot\mathrm{polar}(M)\) can rank different bits. Neither is the same as estimating moments *after the bit flip*. [Muon²](https://arxiv.org/abs/2604.09967) · [AdaMuon](https://arxiv.org/abs/2507.11005)

For the executed update, \((\Delta w_{t,i})^2=4F_{t,i}\). Its second moment is exactly four times the EMA of recent flip indicators, \(p_{t,i}\). An AdaMuon-inspired discrete experiment, `opt=frequency`, ranks positive scores \(w_i m_i/\sqrt{p_{t-1,i}+1/64}\) under the exact flip quota. It then updates \(p\) from the selected mask. The floor keeps an untouched bit's score finite. The Q15 estimate uses two training bytes per selected weight and `opt_second` sets its decay shift (default 6). This measures past movement, including the optimizer's own selection bias. It cannot estimate raw gradient noise. The exact-quota control uses the same momentum reset, candidate eligibility and flip budget.

A stochastic alternative would assign \(p_i=\min(1,\eta[w_i d_i]_+/2)\) to a direction \(d\) and sample flips. It realizes \(\mathbb E[\Delta w_i]=-2w_ip_i\) and variance \(4p_i(1-p_i)\). This matches the feasible part of \(-\eta d\) before clipping. It introduces sampling noise whose effect requires measurement. This rule is derived here for future testing.

Ordinary L2 weight regularization is constant on the binary cube, since \(\|W\|_F^2=N\). A float-style shrink followed by sign projection can change the flip threshold, while an exact binary L2 penalty contributes no preference between candidate weights.

### Matched optimizer results

At width 256 with four-character embeddings and 13,107,200 training characters, the sampled-rank baseline scored 1.70881 and 1.70915 on seeds 0 and 1. Factored normalization plus degree caps scored 1.69821 and 1.69402 on the same windows. The corresponding full-split scores changed from 1.70174 to 1.69412 and from 1.70155 to 1.68714. Paired approximate 95% intervals for the shared-window loss differences were −0.0106 ± 0.0062 and −0.0151 ± 0.0073. These intervals cluster the 1,280 windows by their starting position in 55 consecutive 2,048-character stretches and describe validation-text sampling for each fixed checkpoint pair. Two training seeds do not establish the distribution over initializations.

The five preconditioned matrices at this width have 786,432 weights, 3,072 rows and 1,280 columns in total. They require 34,816 bytes for moments and 3,145,728 bytes for the previous votes during training, plus transient ranking buffers. The 303,744 packed inference weight bytes are identical across optimizer choices. On the four-thread seed-1 run, training time per update increased from 79.8 to 94.6 ms. The observed loss gain is at equal training tokens.

At width 512 and 600 updates, the same rule moved shared-window loss from 1.77870 to 1.76527 on seed 0 and from 1.77287 to 1.77899 on seed 1. The direction of the effect varied with initialization. All four runs used batch 64, four training threads and 609,088 packed weight bytes.

For a wall-time control on width 512, seed 0, the ratio of the original step times suggested a 780-update baseline. It took 99.3 seconds and reached 1.76553. The 600-update factored and capped run took 100.9 seconds and reached 1.76527. Both times include the scheduled in-training validation passes. The baseline processed 30% more training characters. This single-seed comparison found closely matched quality per second.

The short width-256 experiments also distinguish the geometric proposals. On the four-character inputs, normalizing by past flip frequency changed exact-quota loss from 1.77488 to 1.76749 on seed 0 and from 1.77022 to 1.77523 on seed 1. For seed 0, row and column caps alone reached 1.75544 and factored normalization alone reached 1.76658, compared with 1.75349 together. The fixed-point tile polar direction gave 1.76999 in 201 ms per update. The adaptive-radius gains of 1 and 16 gave 1.81694 and 1.78606. On current-character inputs, factored normalization alone gave 1.97706, while the combined rule gave 1.99442. These measurements leave the effect of full-matrix preconditioning open.

### Reproducing the experiments

By default, experimental rules affect the block matrices and wide readout. Embeddings, the vocabulary head, and integer thresholds retain their existing updates. `opt_scope=blocks`, `readout`, or `all` selects other scopes. `opt_keep=1` retains momentum after a flip. `opt_second=6` sets the second-moment EMA shift. Checkpoints contain inference weights and thresholds. They do not support resuming optimizer state.

```sh
BMH=1 BL=1 BH=8 CARGO_TARGET_DIR=bt-opt-next RUSTFLAGS="-C target-cpu=native" \
  cargo build --release --manifest-path bintrain/Cargo.toml
python3 eval/optimizer_sweep.py --variants quota balanced kron polar16 frequency \
  --histories 1 4 --seeds 0 --steps 600 --batch 64 --prefix reproduction
python3 eval/optimizer_sweep.py --variants rank kron_balanced --histories 4 --seeds 0 1 \
  --steps 3200 --batch 128 --width 256 --prefix reproduction_long
```

The harness refuses to overwrite existing runs. The short comparisons use 600 updates at batch 64 and the long comparisons use 3,200 updates at batch 128. All use one block, eight heads, identical training windows within a width and seed, and the shared 1,280-window validation manifest. Histories of one and four characters test both the context-dependent block and the lookup-heavy architecture. Run times depend on CPU affinity, shared cache, memory bandwidth and frequency. The dashboard shows completed results as they arrive.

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

# Binary gates

Experimental character-level transformers with binary weights, binary activations, and binary residual streams. The Rust trainer uses packed XOR/popcount forward passes, integer thresholds, integer backward signals, and integer weight-flip votes. Cross-entropy and sampling use floating point.

## End-to-end binary body training on held-out English

A seven-block transformer initialized with a repeated-symbol induction head reached **0.87591 nats/byte on held-out stories and 1.35411 on Wikipedia** after 98 end-to-end updates. Its matched frozen body scored **0.88237 and 1.36287**. Both arms held the input embeddings and output head fixed. Restoring only the changed projection signs erased the gain. Ranked name recall fell from 14/30 to 4/30, and the trained model lost Mia and her key in free generation. GPT-2 small scored 0.61779 and 0.80050 on the same passages. [Checkpoints, prompt continuations and ablations](experiments/prose/README.md#end-to-end-updates-after-induction-head-initialization)


All seven 300M blocks now receive integer loss gradients through Q, K, V, the attention output and both MLP projections. With 96 updates, soft next-symbol targets and independent flip quotas for Q/K/V, the trained model scored **1.0880 nats/byte on stories and 1.5801 on Wikipedia**. Its matched frozen-body control scored **1.1632 and 1.5891**. Each arm trained its embedding with a fixed vocabulary head. The learned checkpoint, context dictionary and piece tokenizer total **4,844,598 bytes**. Restoring all six projection types to their initial signs while preserving the learned thresholds, offsets and embedding raised development loss from 1.0644 to 1.1543 on stories and from 1.6253 to 1.6398 on Wikipedia.

| Model and training schedule | Story test, trained / frozen | Wikipedia test, trained / frozen | Correct on both prompts, trained / frozen |
|---|---:|---:|---:|
| 893K, 6,400 updates | 1.2166 / 1.4028 | 1.7905 / 2.0165 | 1 / 1 of 12 |
| 300M, 48 updates | 1.2178 / 1.1537 | 1.7874 / 1.7313 | 1 / 2 of 12 |
| 300M, 160 updates, separate Q/K/V quotas | 1.2799 / 1.3450 | 1.7515 / 1.7997 | 0 / 1 of 12 |
| 300M, 96 updates, soft targets | 1.0880 / 1.1632 | 1.5801 / 1.5891 | 2 / 1 of 12 |
| GPT-2 small | 0.6178 | 0.8005 | 8 of 12 |

Each test domain contains 128 held-out passages. The paired 95% bootstrap intervals for the 96-update loss reductions are 0.0691–0.0814 on stories and 0.0032–0.0152 on Wikipedia. Each fit used one training seed. Relative to the frozen body, the 96-update fit changed 65,613 Q signs, 65,380 K, 65,527 V, 130,970 attention output, 70,554 MLP input and 130,214 MLP output. The 160-update fit changed 3,462,121 signs and also improved on its own frozen control. With the same generation seed, the 96-update model continued both red- and blue-box prompts with “door, and the dog had done” and lost the original referent. GPT-2 leads on held-out likelihood and fact recall.

The experiment directory contains the trained and frozen checkpoints, scores for individual passages, six fixed generations per model, and the paired recall losses. [Run the models](experiments/prose/README.md)

## 300 million binary weights

The seven-layer, 32-head transformer at width 2,048 contains **300,001,280 binary weights**. Its 31,732 context embeddings contain 64,987,136 signs, the blocks contain 234,881,024, and its 65-symbol output head contains 133,120. Q, K, V, causal attention outputs, MLP activations and residual streams are binary. The forward pass uses XOR/popcount, integer thresholds and Boolean residual gates. Training uses floating point for vocabulary selection, target estimates, gate statistics and cross-entropy. The terminal softmax uses floating point.

On Tiny Shakespeare, the local fit reached **1.58266 nats/byte in 74.0 seconds** on one CPU core. The width-16 E2M1 control reached **1.67446 in 131.9 seconds**. Each received the same dictionary and next-byte target table, then sampled 57,344 windows of 32 bytes. Their samplers select different training offsets. Both scored the same 111,520 held-out targets. The paired loss reduction was 0.09180 with a 95% block-bootstrap interval of 0.08201–0.10248. The validation split was reused during tuning.

| Fit | Sampled windows | Stored bytes | Archive bytes | Fit (s) | Full loss ↓ |
|---|---:|---:|---:|---:|---:|
| Local fits, five gates per sublayer, width 2048 | 57,344 | 365,444 | 332,256 | 74.0 | 1.58266 |
| E2M1, width 16 | 57,344 | 373,798 | 289,436 | 131.9 | 1.67446 |
| E2M1, width 20 | 57,344 | 454,294 | 349,600 | 127.9 | 1.63756 |
| Stagewise, seed 0, width 2048 | 8,192 | 363,579 | 330,355 | 195.9 | 1.58221 |
| Stagewise, seed 1, width 2048 | 8,192 | 365,248 | 332,040 | 191.6 | 1.58242 |
| Stagewise dense projections, width 2048 | 16,384 | 7,811,864 | 7,779,677 | 135.9 | 1.58269 |
| Width control, width 512 | 8,192 | 310,192 | 277,830 | 27.8 | 1.60461 |

Stored bytes include the packed checkpoint and required dictionary. Archive bytes apply another lossless zstd pass to each file. The width-16 E2M1 archive is smaller than the local binary archive. The width-20 E2M1 archive is larger and scored 1.63756. The E2M1 controls target the on-disk byte budget. Each has seven layers, quantized E2M1 forward weights with scales, FP32 activations and AdamW. They have fewer matrix parameters than the width-2,048 binary model.

**What the blocks learned.** The local fitter partitions the sampled windows equally across the 14 sublayers and fits each correction against the initialized embedding. It selects up to five residual gate rows per sublayer by their estimated reduction in cross-entropy on a separate half of its windows. At inference, each fitted attention or MLP sublayer receives the actual preceding residual. Bypassing all seven blocks gave 1.58557. Each successive block lowered loss in this checkpoint. Restricting attention to the current byte gave 1.58684. The slower stagewise method propagates its sample through each fitted sublayer before estimating the next one. It reached 1.58221 and 1.58242 on two seeds. Swapping the earlier prefix while preserving the last eight bytes changed loss by −0.00101 ± 0.00349 for the local model and +0.00088 ± 0.00422 for stagewise seed 0. Both intervals include zero. The self-only ablation measures attention to all previous positions, including the last eight.

**What the parameter count measures.** The local checkpoint expands to 37,500,160 bytes of packed signs, or 37,989,576 bytes in the ordinary checkpoint with integer thresholds and metadata. It changes 71,192 body signs relative to seeded initialization. Fitting dense Q/K/V and MLP input projections changed 13,238,688 body signs and scored 1.58269. Its 7,811,864-byte footprint reflects those extra learned weights. The compact results depend heavily on the training-derived context embeddings and vocabulary head.

**Time and memory.** Fit times include dictionary and target preparation and process launch through checkpoint export. The matched width-16 and local fits ran serially on the same pinned core and reproduced byte-identical files on repeat. The dense stagewise projection fit used 6 threads. Local fitting peaked at 1306 MiB, E2M1 fitting/scoring at 415 MiB and shared preparation at 1289 MiB. Inference was slower for 300M binary. Median single-core times were 579.3 µs/byte for the local checkpoint and 14.9 µs/byte for width-16 E2M1, covering all 65 normalized probabilities. The scorer uses packed binary prefill and incremental E2M1 with weights decoded to FP32. The inference timings use the first 128 shared windows, one warm-up and three interleaved timed trials per checkpoint.

The experiment includes the trained files, per-window losses and commands. The full data catalog records timings, per-layer losses, CPU time, peak RSS, archive sizes and checksums. [Checkpoints](experiments/scale300) · [Data catalog](web/context-results.json)

### Reproducing the 300M comparison

Run from the repository root with Rust, NumPy 2, CPU PyTorch and zstd. Replace CPU 2 with an available core. Each command below fits a model. The binary command also scores the full split, shared manifest, and self-only attention and checks 32 windows with the independent Python decoder.

```sh
taskset -c 2 experiments/scale300/reproduce.sh /tmp/scale300 budget
taskset -c 2 experiments/scale300/reproduce.sh /tmp/scale300 fp4-16-1792
```

To score the published 300M checkpoint directly with the 31,732-row dictionary:

```sh
BL=7 BH=32 BMH=1 RUSTFLAGS='-C target-cpu=native' cargo build --release --locked --bin bintrain --manifest-path bintrain/Cargo.toml
bintrain/target/release/bintrain d=2048 fan=1 hx=0 ls=3.4 previous=1 attfallback=1 attchannels=0 \
  contexts=experiments/scale300/ctx31732.bin \
  load=experiments/scale300/budget/binwa_gate_2048_0_budget.weights contextwindows=full
```

## Standalone binary byte-context transformers

On Tiny Shakespeare, a width-512 binary transformer with 25,993 input rows reached **1.60844 and 1.60752 nats/byte** across 111,520 held-out targets. The corresponding checkpoints and dictionaries occupy **185,257 and 184,902 bytes**. The strongest measured E2M1 subword transformer under a 224,148-byte cap reached **1.62582**. At 13,999 input rows, binary reached **1.63461 and 1.63300** at 105,129 and 105,376 bytes. The E2M1 subword model at 116,315 bytes reached **1.67976**. Each byte count includes the complete inference files.

Each input ID denotes the longest known byte suffix of length at most eight ending at that position. A 32-character window starts with empty history. One eight-head causal attention block, a binary MLP, Boolean residual gates and a dense binary vocabulary projection predict every next byte. The output has 65 normalized probabilities. Forward matrices, hidden activations and residuals are packed signs. Dot products and thresholds are integers. Terminal softmax, vocabulary selection, initialization and gate-fitting statistics use floating point.

The block's incremental contribution is small. Bypassing it in the two 25,993-row models gives **1.60902** on both seeds. Restricting attention to the current position gives **1.61186 and 1.61092**. At 13,999 and 33,993 rows, the block improves full loss on one seed and worsens it on the other. Per-window paired intervals, earlier-prefix swaps and all controls are available in the [context results](web/context-results.json).

With the 25,993-row dictionary, the binary fits took 17.92–18.23 seconds on one pinned CPU, including 4.90 seconds for the shared vocabulary fit. The width-12, one-layer E2M1 control saw the same 31,648 training windows and reached 1.75061 at 230,578 bytes in 23.70 seconds. The width-32, two-layer E2M1 reached 1.62826 at 540,814 bytes in 75.79 seconds. On the full split, seed 1's paired loss reduction against that control was 0.02075 nats/byte (95% block-bootstrap interval 0.01076–0.03177). The interval describes validation text variation. Each E2M1 configuration used one seed.

An inference specialization skips value and gate rows when their integer thresholds prove that the residual lane cannot change. For gates that can open, it tests the exact Hamming radius. Both binary seeds took 3.01–3.05 µs/byte through normalization, down from 4.18–4.19 with dense gates. The width-12 E2M1 took 2.74 µs/byte and the two-layer width-32 model took 8.64. Full-window losses match to the 12 decimal places written by the scorer.

### Fitting the transformer

1. Count training continuations for suffixes of up to eight bytes. Alternate 512-byte chunks between two folds. Smooth each conditional distribution toward its shorter suffix. Score candidate rows on held-out fold counts and penalized pooled likelihood, and select a suffix-closed vocabulary under the requested row budget.
2. Allocate the binary residual lanes across output bytes. Each output head row has positive weights on its own lanes and negative weights elsewhere. Fit each embedding as a thermometer code for the smoothed target probabilities. A penalty for changing levels relative to the shorter suffix trades training cross-entropy for checkpoint bytes.
3. Freeze the input and vocabulary matrices and use integer flip votes to train the attention and MLP. Then fit their output gates directly in Rust. For a lane owned by byte $j$, switching its sign changes the logit for $j$ relative to every other class by $\delta=\pm4s$, where $s$ is the logit scale. The cross-entropy gain at one position is $1_{y=j}\delta-\log(1+p_j(\exp(\delta)-1))$. Estimate a binary row from correlations between hidden signs and target-minus-sampled-class indicators. On fresh training windows, accumulate the gain by Hamming distance to the row and choose its firing threshold. Recompute probabilities between rounds. Gains for simultaneous gate installations are approximate.
4. Store the embedding levels relative to their parent row and encode body matrices relative to their seeded initialization. Loading restores the ordinary packed weights. At 25,993 rows the sign matrices occupy **1,700,480 bytes** after decoding. The trainer also keeps byte signs for updates and allocates separate work buffers. Its peak RSS and that of the shared vocabulary fit are recorded separately.

Both families receive the same input IDs and training-only target table for the same-context controls. The E2M1 initialization uses a frequency-weighted low-rank approximation to the target log probabilities, followed by CPU PyTorch AdamW with quantized forward weights. The single-layer controls match the binary fit's number of sampled 32-byte windows, including all windows used to propose and score binary gates. The two-layer controls receive 44,800 windows. The dataset and validation windows were reused during tuning.

### Reproducing the context comparison

Run from the repository root with CPU PyTorch, NumPy, zstd, GNU time and a Rust toolchain. Use an available CPU ID in place of 2. Each output directory caches completed runs. Use a fresh directory for new timings.

```sh
BL=1 BH=8 BMH=1 RUSTFLAGS='-C target-cpu=native' cargo build --release --manifest-path bintrain/Cargo.toml
trainer=bintrain/target/release/bintrain
taskset -c 2 python eval/context_benchmark.py --budget 14000 /tmp/ctx14 "$trainer" binary0 binary1 fp4-12 fp4-32-long
taskset -c 2 python eval/context_benchmark.py --budget 26000 /tmp/ctx26 "$trainer"
taskset -c 2 python eval/context_benchmark.py --budget 34000 /tmp/ctx34 "$trainer" binary0 binary1 fp4-32-long
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python eval/context_results.py /tmp/ctx14 /tmp/ctx26 /tmp/ctx34
```

Fit times include one vocabulary fit and process startup through writing the checkpoint. They exclude search and post-fit scoring. The benchmark also reports both formats with another zstd pass over each stored file. Inference timing includes context lookup, the whole block, all logits and normalization, after checkpoint loading. Binary evaluates a complete window in one forward pass. The Rust E2M1 implementation uses cached keys and values and FP32 arithmetic over decoded E2M1 weights. The measurement is window scoring on one CPU. [Trained checkpoints, dictionaries and per-window losses](experiments/contexts)

## Standalone binary piece transformers

The transformer predicts every piece, including the initial distribution. Each network has learned binary input embeddings, causal multi-head Hamming attention, a binary MLP, Boolean residual gates and a learned binary output matrix. Distances and thresholds produce integer logits. The terminal softmax and the tokenizer's segmentation probabilities use floating point. Ranking noise-contrastive estimation uses 64 independently sampled noise IDs per target during training. Full-vocabulary inference reads every output row. All these results use the transformer alone.

A width-128, one-block transformer with 2,048 pieces reached 1.7265 and 1.7461 nats/byte on two seeds. Restricting attention to the current piece increased loss to 1.7604 and 1.7510. Both checkpoints use 98,360 bytes plus the same 14,857-byte vocabulary. For seed zero a single-core reproduction took 139.6 seconds, peaked at 25.4 MiB RSS and produced identical checkpoint bytes. Fitting the vocabulary originally took another 28.8 seconds. The 3-layer width-32 E2M1 control with the same vocabulary and deterministic segmentation scored 1.7706 at 126,059 bytes. The historical character-level E2M1 control scored 1.7589 at 115,272 bytes of packed matrices and scales, excluding its auxiliaries.

At 4,096 pieces the previous-piece attention configuration scored 1.6818 and 1.6809 on two seeds, using 200,571 bytes including the vocabulary. Shared losses increased to 1.6852 and 1.6814 when attention could only read the current piece. Another sampled configuration reached 1.6758 and **improved** to 1.6730 with self-only attention. A vocabulary of 8,192 pieces gave 1.6812 at 388,640 bytes. Increasing vocabulary size alone did not reliably improve loss. The dashboard and [machine-readable results](web/piece-results.json) include individual runs and measured times. [Checkpoints and per-window losses](experiments/pieces)

With the four sampled segmentations, frequency-initialized biases and a higher AdamW learning rate, E2M1 reached **1.6897 shared / 1.6798 full** at 116,315 bytes (2,048 pieces) and **1.6340 / 1.6258** at 224,148 bytes (4,096 pieces). These controls beat the binary checkpoints above on byte loss. The 4,096-piece binary model with lagged embeddings reached 1.6731 at 200,571 bytes and 1.6427 at 384,913 bytes when widened to 256. Initializing the two binary vocabulary matrices by fitting the adjacent-piece counts reached 1.6867 at width 128. Results use the same normalized byte decoder.

For the frequency-initialized 4,096-piece control use `NL=3 BS=48 PIECE_BIAS_PRIOR=1 WEIGHT_LR=0.0025 LRB=0.0025`, 3,800 steps, seed zero, and the sampled training segmentations. The compact frequency-initialized control uses two layers and 3,500 updates.

### Measurement and reproduction

Tiny Shakespeare's final tenth is held out. Each window begins with one observed byte and has 32 target bytes. Full validation contains 3,485 adjacent windows (111,520 targets). The shared sample has 1,280 fixed windows (40,960 targets). At the left edge the transformer's BOS distribution is length-biased and summed over possible offsets within a piece. At each following boundary the beam-one decoder assigns all completed mass to its most probable history. Incomplete spellings keep their conditional mass. This defines a normalized causal byte model. Exact marginalization over all token histories would define a different predictor. The tokenizer fit sees training text only. The validation windows were reused for model selection.

Binary fits use a single pinned CPU, batch 48 or 64, and integer votes. Some fits mix the deterministic segmentation with three posterior draws from the same training text. The E2M1 controls use PyTorch CPU AdamW, E2M1 forward matrices with one FP16 scale per 32 weights and FP32 activations. Stored bytes in the piece tables include the file header, all auxiliary values, and the same front-coded vocabulary. Inference times cover all next-byte probabilities and use one Rust decoder for both families, with previously decoded FP32 matrices for E2M1. Neither timing includes loading the checkpoint. Fit times exclude search and vary with core contention.

Run from the repository root on an AVX2 Linux CPU. The Rust trainer pins its dependency in Cargo. Tokenizer fitting requires SentencePiece and the Python checks require NumPy and PyTorch. The stored vocabularies suffice for retraining and scoring.

```sh
export BL=1 BH=8 BMH=1 RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR=bt-pieces
cargo build --release --manifest-path bintrain/Cargo.toml
trainer=bt-pieces/release/bintrain
run=experiments/pieces/samp2k
vocab=experiments/pieces/u2048.uni
windows=eval/float-b128-windows.txt
$trainer $(cat "$run/args") load="$run/model.weights" bytewindows="$windows" windowloss=/tmp/piece-rows
$trainer $(cat "$run/args") load="$run/model.weights" bytewindows=full
$trainer $(cat "$run/args") load="$run/model.weights" bytewindows="$windows" selfonly=1
python eval/piece_reference.py "$vocab" "$run/model.weights" /tmp/piece-rows
taskset -c 0 $trainer $(cat "$run/args") out=/tmp/reproduce-binary
cmp /tmp/reproduce-binary/*.weights "$run/model.weights"
python eval/fit_unigram.py 2048 /tmp/vocab.uni && cmp /tmp/vocab.uni "$vocab"
```

For the matched control, export the identical four training tokenizations with the Rust seed and temperature. Each fit samples windows independently without crossing segment boundaries. Set `BS`, steps and seed to the binary run's values. `fp4d`, `fp4layers` and `fp4heads` must match the stored control. The header checks dimensions and vocabulary signature. Each run's directory contains its raw shared and contiguous losses. The independent NumPy implementation unpacks a binary checkpoint into signed matrices and recomputes attention, gates, logits and byte likelihood. The Rust E2M1 scorer is checked against the Python decoder with traced PyTorch logits on all 1,280 shared windows.

```sh
$trainer pieces="$vocab" seed=0 piece_temp=0.8 export_segments=/tmp/training.seg
BS=48 NL=3 RUNS=/tmp/piece-fp4 PIECES="$vocab" SEGMENTS=/tmp/training.seg \
  taskset -c 0 python train.py fp4 sum 0 3500 32
weights=/tmp/piece-fp4/fp4_sum_32_0_ste.json.e2m1
$trainer pieces="$vocab" fp4pieces="$weights" fp4d=32 fp4layers=3 bytewindows="$windows"
NL=3 PIECES="$vocab" LOAD_E2M1="$weights" TRACE=/tmp/piece-fp4/fp4_sum_32_0_ste.json.forward \
  python train.py fp4 sum 0 3500 32
```

## Directly fitting binary suffix gates

On Tiny Shakespeare a suffix model with Boolean gates trained in seconds on one CPU core. It improved on the best measured float transformer under each of the four weight caps below. Loss is negative log likelihood in nats per character on the same 1,280 windows (40,960 targets). The float column here retains float32 quality and charges only four bits per embedding or matrix weight. Binary sizes include the complete serialized model, including the learned tree, filter seeds and stage gains.

| Binary checkpoint | Bytes | Shared loss | Full split | Fit, s | Float width × layers | Four-bit bytes | Float shared loss |
|---|---:|---:|---:|---:|---|---:|---:|
| Compact | 94,479 | 1.7178 | 1.7153 | 6.5 | 64 × 4 | 102,464 | 1.7349 |
| Middle | 174,748 | 1.6424 | 1.6400 | 15.6 | 128 × 2 | 204,928 | 1.6819 |
| Wide | 360,851 | 1.6102 | 1.6074 | 19.1 | 128 × 4 | 401,536 | 1.6292 |
| Largest | 1,065,617 | 1.5813 | 1.5763 | 25.8 | 256 × 4 | 1,589,504 | 1.5963 |

The suffix fits are deterministic. A second fit reproduced all four files byte for byte. Another single-core fit of the largest model took 18.3 seconds and peaked at 252 MiB RSS. Times exclude search and validation rescoring. Float references use 3,200 updates at batch 128 and one seed per configuration. The suffix learner repeatedly scans the same training corpus, with one scan to select each stage's gates and another to apply them. The two methods have different token-processing budgets. Both restrict predictions to at most 32 preceding characters and reserve the final tenth for validation. Full-split scoring covers 111,520 targets in contiguous 32-character windows.

### Fitting rule

A causal suffix and a character-tree node identify a candidate feature. Its excitatory and inhibitory gates can add or subtract a fixed integer vote. For a given stage, let \(z_i\) be the existing branch logit, \(y_i\) the binary branch label, and \(I_k\) the examples addressed by feature \(k\). For each sign \(s\in\{-1,1\}\), accumulate the saving

\[
G_s(k)=\sum_{i\in I_k} [\ell(y_i,z_i)-\ell(y_i,z_i+s g)].
\]

Here \(g\) is the stage gain in logit units. A small fixed-point lookup table supplies per-example logistic-loss differences. Gates whose savings exceed the configured storage penalty enter the bank for that sign. The next stage trains against the updated votes, including occasional filter false positives. The tree groups characters with similar distributions of preceding text. Exact and case-folded suffixes share evidence across occurrences. The larger configurations also use word length and case.

Each bank is a static XOR filter. Three addressed cells contribute eight independent bitwise XORs. A Boolean equality gate fires when their parity bits match the query fingerprint. Peeling the training keys gives an exact assignment for inserted keys and occasional false positives for other keys. The fit uses integer statistics and floating-point loss tables and tree costs. The forward features are Boolean, the readout accumulates signed integers, and the terminal readout converts branch scores to probabilities. This is a suffix-based character model with a learned output tree. It has no transformer blocks or binary residual stream of its own.

At inference, groups with the same suffix and seed reuse the hash across banks. Full-distribution inference on the largest checkpoint fell from 77.6 to 30.5 µs per character. To generate a character, the standalone sampler evaluates only the visited tree nodes using conditional inverse-CDF sampling.

### Adding a binary transformer

An independently trained one-block packed transformer uses the ordinary binary residual stream. The terminal readout scales its logits by 0.15 and the gates' log probabilities by 0.85 and normalizes over the vocabulary. The coefficient was selected on the final 5% of the training portion using models fit only to the preceding text. Refitting on the training portion and adding a width-128 transformer gives **1.5717** at **1,096,135 bytes** and **42.6 seconds** total fit time. A width-256 transformer gives **1.5712** on the shared windows and **1.5664** on the full split, using **1,165,821 bytes** and **156.7 seconds**. The two fits in each pair ran separately on one core. The measured advantage applies to these character models and this corpus.

### Binary EGGROLL experiment

EGGROLL evaluates low-rank ES perturbations and accumulates reward-weighted outer products. For binary matrices we sample sparse row and column sign vectors and install either sign of their outer product on its support. The remaining weights retain their original values. The two legal candidates differ by a rank-one matrix. Each pair sees identical text. After restoring the base weights, we add the signed loss difference times the outer product to integer momentum and project it into a Hamming-budgeted flip. The implementation evaluates packed candidates explicitly. The paper's batched low-rank floating-point evaluation speedup does not carry over to this implementation. [Official EGGROLL description](https://eshyperscale.github.io/)

| Update at width 256 | Pairs | Shared loss | Wall time on 4 threads |
|---|---:|---:|---:|
| Existing vote ranking | — | 1.77386 | 28.6 s |
| Binary EGGROLL, stride 8 | 8 | 3.80869 | 31.3 s |
| Binary EGGROLL, stride 16 | 32 | 3.82077 | 33.7 s |

These runs use seed 0, four-character embeddings, 303,744 packed weight bytes, and 600 updates of 64 sampled training windows per update. Each ES pair evaluates its share of the batch twice. EGGROLL retains 9,733,412 bytes of signed integer momentum, including thresholds and biases. Sparse candidates and selection scratch use additional temporary memory. The poor loss here motivated fitting each suffix gate on the examples it affects.

### Reproduce the suffix and four-bit comparisons

Run from the repository root. Choose an available logical CPU for `taskset`. The benchmark requires a new output directory. Re-scoring the saved files checks the training result independently of the fitting loop.

```sh
BMH=1 BL=1 BH=8 RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR=bt-egg \
  cargo build --release --locked --manifest-path bintrain/Cargo.toml
taskset -c 0 python3 eval/suffix_benchmark.py /tmp/suffix-reproduction
taskset -c 0 bt-egg/release/bintrain d=128 hx=2 attfallback=1 ls=0.6 wmul=1.5 \
  r0=3e-3 dec=6 pinit=1 rb=0.1 bsz=32 steps=600 threads=1 ev=200 \
  name=transformer128 out=/tmp/suffix-reproduction
bt-egg/release/suffix_gates dev=0 load=experiments/suffix/largest.weights \
  'prompt=My lord, ' generate=300
bt-egg/release/bintrain d=128 hx=2 attfallback=1 ls=0.6 \
  load=experiments/suffix/transformer128.weights infer=1 \
  joint=experiments/suffix/largest.weights shares=0,0.15,1 \
  windows=eval/float-b128-windows.txt
NL=2 BS=128 FINAL_WINDOWS=eval/float-b128-windows.txt RUNS=/tmp/e2m1 \
  taskset -c 0 python3 train.py fp4 sum 0 3200 128
python3 eval/compare_suffix.py /tmp/suffix-reproduction/middle.windows \
  /tmp/e2m1/fp4_sum_128_0_ste.json
```

The E2M1 control packs weights into nibbles (magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6) with one FP16 absmax scale per 32 weights. Embeddings, linear matrices and the output head use these quantized values in every forward pass. CPU PyTorch emulates the matmuls in FP32 and trains FP32 master weights with AdamW and a straight-through derivative. Biases, output gain and attention offsets remain in floating point. The packed matrix budget is 4.5 bits per weight including scales. It excludes auxiliary parameters and training memory.

| One-core comparison | Binary / E2M1 bytes | Shared loss, binary / E2M1 | Fit seconds, binary / E2M1 | Full-split loss reduction (95% interval) |
|---|---:|---:|---:|---:|
| Compact vs 64 × 4 | 94,479 / 115,272 | 1.7178 / 1.7589 | 6.5 / 537.1 | 0.0387 (0.0321–0.0452) |
| Middle vs 128 × 2 | 174,748 / 230,544 | 1.6424 / 1.6911 | 15.6 / 753.8 | 0.0493 (0.0395–0.0607) |

Each interval resamples paired contiguous blocks of 2,048 validation characters 5,000 times. It describes variation across held-out text for these trained models. The FP32 reruns took 495.4 and 705.8 seconds, respectively. Baseline fit times include periodic evaluations through the final update and exclude post-training rescoring and sampling. CPU affinity was pinned to one logical processor per fit, with other experiments sharing the host. Native four-bit training and inference kernels were not benchmarked.

To reproduce the width-256 transformer component, use the same Rust command with `d=256 bsz=64 steps=1000` and a distinct output name. Both refits reproduced the published transformer checkpoints byte for byte. To reproduce the compact E2M1 control, use `NL=4` and width 64. The shared-window manifests, contiguous validation losses and training curves for the two E2M1 and two FP32 controls are available alongside the binary checkpoints.

For a separate inference comparison, both implementations produced all 65 character probabilities at all 32 positions of each of the first 200 shared windows. Three alternating trials used the same logical CPU with batch one. The compact gates took a median 8.15 µs/character against 41.53 for the width-64 transformer. The middle gates took 19.84 against 32.04 for width 128. The PyTorch inference benchmark uses shape-matched E2M1 weights decoded once into resident FP32 matrices before timing. For example, run `NL=2 BENCH_MODE=distribution REPS=200 taskset -c 0 python3 benchf.py 128 1` and compare with `taskset -c 0 bt-egg/release/suffix_gates dev=0 load=experiments/suffix/middle.weights bench=200`.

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

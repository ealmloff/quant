#!/usr/bin/env bash
# Run from the repository root. Pin this process to one available CPU for timing.
set -euo pipefail
root=${1:?provide an output directory}
variant=${2:-budget}
threads=${THREADS:-1}
python=${PYTHON:-python3}
mkdir -p "$root"
root=$(realpath "$root")
vocab="$root/ctx31732.bin"
targets="$root/discount"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ ! -s "$vocab" ]]; then
    "$python" eval/fit_context_tree.py "$root" 31732 --folds
fi
if [[ ! -s "$targets/targets.bin" ]]; then
    "$python" eval/context_discount.py "$vocab" "$targets"
fi
if [[ "$variant" == fp4-* ]]; then
    IFS=- read -r _ width steps <<< "$variant"
    BS=32 NL=7 NH=4 PIECE_BIAS_PRIOR=1 WEIGHT_LR=.0025 LRB=.0025 \
        FINAL_WINDOWS=eval/float-b128-windows.txt CONTEXTS="$vocab" \
        CONTEXT_TARGETS="$targets/targets.bin" RUNS="$root/$variant" \
        "$python" train.py fp4 sum 0 "$steps" "$width"
    exit
fi

layers=7 heads=32 width=2048 windows=8192 seed=0
extras=()
case "$variant" in
    finelanes) ;;
    seed1) seed=1 ;;
    fastlanes) windows=2048 ;;
    smalllanes) layers=1; heads=8; width=512 ;;
    finefeatures) windows=16384; extras+=(fitfeatures=1) ;;
    local|localfeat|budget)
        windows=57344
        extras+=(localstages=1)
        if [[ "$variant" == budget ]]; then extras+=(gatelimit=5); fi
        if [[ "$variant" == localfeat ]]; then extras+=(fitfeatures=1); fi ;;
    *) echo "Unknown variant: $variant" >&2; exit 2 ;;
esac
export BL=$layers BH=$heads BMH=1 CARGO_TARGET_DIR="$root/build-$layers"
export RUSTFLAGS='-C target-cpu=native'
cargo build --release --locked --bin bintrain --manifest-path bintrain/Cargo.toml
trainer="$CARGO_TARGET_DIR/release/bintrain"
dest="$root/$variant"
args=("contexts=$vocab" "d=$width" fan=1 hx=0 attfallback=1 attchannels=0 previous=1 ls=3.4)
if [[ "${PLAIN:-0}" == 0 ]]; then extras+=(compact=1); fi
"$trainer" "${args[@]}" "unaryinit=$targets/targets.bin" "held0=$targets/held0.bin" \
    "held1=$targets/held1.bin" rowshift=1 codecost=.00020 pinit=1 gs=3.2 steps=0 \
    bsz=16 r0=.000006 rb=.004 vk=lookup fitonly=1 bodyonly=1 "fitresidual=$windows" \
    fitlanes=1 rowdebias=1 valwindows=32 "threads=$threads" "fitcache=${FITCACHE:-8192}" \
    "seed=$seed" "out=$dest" "name=$variant" "${extras[@]}"
checkpoint="$dest/binwa_gate_${width}_${seed}_$variant.weights"
for mode in full shared self; do
    score=(contextwindows=full)
    case "$mode" in
        full) score+=("levelsloss=$dest/levels.tsv");;
        shared) score=(contextwindows=eval/float-b128-windows.txt);;
        self) score+=(selfonly=1);;
    esac
    "$trainer" "${args[@]}" "load=$checkpoint" "${score[@]}" "contextcache=${CONTEXTCACHE:-8192}" "windowloss=$dest/$mode.tsv"
done
"$python" eval/context_reference.py "$checkpoint" "$vocab" "$dest/full.tsv" --count 32

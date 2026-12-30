#!/usr/bin/env bash
# Run at the repo root with the prepared coordinate-seven corpora and Python env.
set -euo pipefail
work=$(realpath "${1:?prepared corpus directory}")
stage=${2:-all}
p=$(realpath experiments/prose)
out="$work/induction"
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RUSTFLAGS='-C target-cpu=native'
export CARGO_TARGET_DIR="$work/build-coordinate-seven" BL=7 BH=32 BMH=1
cargo build --release --locked --manifest-path bintrain/Cargo.toml --bin bintrain
bin="$CARGO_TARGET_DIR/release/bintrain"
a=(codec="$work/pieces.bin" contexts="$work/contexts.bin" d=2048 ls=12 previous=1 attfallback=1 attchannels=0)

initialize() {
    "$bin" "${a[@]}" load="$p/coordinate-seven/frozen.bsz" repack="$out/template.ordinary"
    python "$p/fit_name_attention.py" "$out/template.ordinary" "$work" "$work/train.raw" \
        "$out/lex.ordinary" "$out/frozen.ordinary" --reserve-pairs 24
    python "$p/fit_induction.py" "$out/frozen.ordinary" "$work" "$work/train.raw" \
        "$out/disabled.ordinary" "$out/body.ordinary" --warm-output "$out/warm.ordinary"
    python "$p/swap_replay.py" "$work" "$work/train.raw" "$out/swaps.bin"
    for arm in frozen body; do
        "$bin" "${a[@]}" load="$out/$arm.ordinary" compact=1 mixedseed=1 repack="$out/$arm.bmx"
    done
}

predecessor() {
    python "$p/fit_induction.py" "$out/frozen.ordinary" "$work" "$work/train.raw" \
        "$out/predecessor-disabled.ordinary" "$out/predecessor.ordinary" --predecessor
    "$bin" "${a[@]}" load="$out/predecessor.ordinary" compact=1 mixedseed=1 repack="$out/predecessor.bmx"
}

fit() {
    local arm=$1 extra=()
    case "$arm" in
        stationary) extra=(freezebody=1) ;;
        quota) extra=(opt=quota opt_scope=blocks) ;;
        upper) extra=(rotatecount=3) ;;
        tuned) ;;
        *) echo "Unknown training arm $arm" >&2; return 2 ;;
    esac
    "$bin" "${a[@]}" corpus="$work/codes.bin" load="$out/warm.ordinary" softmix=.75 \
        softdict="$work/teacher/contexts.bin" softtargets="$work/teacher/targets.bin" \
        freezeemb=1 freezehead=1 rotateblocks=1 blockverify=12 verifyswaps="$out/swaps.bin" \
        steps=98 bsz=12 valwindows=24 ev=14 r0=.000018 rb=.00018 wmul=2.5 dec=6 rend=.15 \
        threads=2 qkvbudget=1 rankfallback=1 compact=1 mixedseed=1 seed=0 vk=lookup \
        "${extra[@]}" fitonly=1 name="$arm" out="$out"
    cp "$out/binwa_gate_2048_0_$arm.weights" "$out/$arm.bmx"
}

evaluate() {
    local arm=$1 weights="$out/$1.bmx"
    for split in dev test confirm; do
        python "$p/score.py" --generate --tokens=96 "$bin" "$p/benchmark/$split.json" \
            "$out/$arm-$split.json" "${a[@]}" load="$weights"
    done
    python "$p/score.py" "$bin" "$p/benchmark/audit.json" "$out/$arm-audit.json" "${a[@]}" load="$weights"
    python "$p/score.py" "$bin" "$p/benchmark/prefix.json" "$out/$arm-prefix.json" "${a[@]}" load="$weights"
    python "$p/continuity.py" "$out/$arm-cont.json" "$bin" "${a[@]}" load="$weights"
    python "$p/facts.py" "$out/$arm-facts.json" "$bin" "${a[@]}" load="$weights"
    python "$p/facts.py" --sample "$out/$arm-sampled-facts.json" "$bin" "${a[@]}" load="$weights"
    python "$p/names.py" "$out/$arm-names.json" "$bin" "${a[@]}" load="$weights"
    python "$p/names.py" --manifest "$p/benchmark/confirm.json" "$out/$arm-fresh-names.json" \
        "$bin" "${a[@]}" load="$weights"
    if [[ $arm =~ ^(stationary|tuned|quota|upper|conditional|routedfrozen|recent)$ ]]; then
        for split in test confirm; do
            python "$p/sample_names.py" "$p/benchmark/$split.json" "$out/$arm-$split-sampled.json" \
                "$bin" "${a[@]}" load="$weights"
        done
    fi
}

conditional() {
    local source arm
    for source in stationary upper; do
        arm=conditional
        if [[ $source == stationary ]]; then arm=routedfrozen; fi
        "$bin" "${a[@]}" load="$out/$source.bmx" repack="$out/$source.ordinary"
        python "$p/fit_copy_queries.py" "$out/$source.ordinary" "$work" "$work/train.raw" \
            "$out/$arm.ordinary" --mlp --induction
        "$bin" "${a[@]}" load="$out/$arm.ordinary" compact=1 mixedseed=1 repack="$out/$arm.bmx"
    done
}

recent() {
    "$bin" "${a[@]}" load="$out/routedfrozen.bmx" repack="$out/routedfrozen.ordinary"
    python "$p/fit_recent_symbols.py" "$out/routedfrozen.ordinary" "$work" "$out/recent.ordinary"
    "$bin" "${a[@]}" load="$out/recent.ordinary" compact=1 mixedseed=1 repack="$out/recent.bmx"
}

pack_layers() {
    local arm
    for arm in tuned upper conditional routedfrozen recent; do
        "$bin" "${a[@]}" load="$out/$arm.bmx" repack="$out/$arm.blx" compact=1 mixedseed=1 \
            seedlayers=0,3,2,1,4,5,6
    done
}

ablate() {
    local arm split weights
    for arm in tuned stationary; do
        "$bin" "${a[@]}" load="$out/$arm.bmx" repack="$out/$arm.ordinary"
    done
    python "$p/induction_ablation.py" "$out/stationary.ordinary" "$out/tuned.ordinary" \
        "$out/tail.ordinary" "$out/off.ordinary"
    for arm in tail off; do
        weights="$out/$arm.ordinary"
        for split in test confirm audit; do
            python "$p/score.py" "$bin" "$p/benchmark/$split.json" \
                "$out/$arm-$split.json" "${a[@]}" load="$weights"
        done
        python "$p/names.py" "$out/$arm-names.json" "$bin" "${a[@]}" load="$weights"
        python "$p/names.py" --manifest "$p/benchmark/confirm.json" "$out/$arm-fresh-names.json" \
            "$bin" "${a[@]}" load="$weights"
        python "$p/facts.py" "$out/$arm-facts.json" "$bin" "${a[@]}" load="$weights"
    done
}

case "$stage" in
    all) initialize
         predecessor
         for arm in stationary tuned quota upper; do fit "$arm"; done
         conditional
         recent
         pack_layers
         for arm in frozen body stationary tuned quota predecessor upper conditional routedfrozen recent; do evaluate "$arm"; done
         ablate ;;
    ablate) ablate ;;
    recent) recent ;;
    pack) pack_layers ;;
    conditional) conditional ;;
    initialize) initialize ;;
    predecessor) predecessor ;;
    fit) fit "${3:?stationary, tuned, quota or upper}" ;;
    evaluate) evaluate "${3:?arm name}" ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac

#!/usr/bin/env bash
# From the repository root, after preparing WORK and WORK/teacher.
set -euo pipefail
arm=${1:?initialize, mean, paired, contrast, capped, frozen, contrast-frozen, selected, query or mlp}
work=$(realpath "${2:?prepared work directory}")
p=$(realpath experiments/prose)
out="$work/verified-seven"
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RUSTFLAGS='-C target-cpu=native'
export CARGO_TARGET_DIR="$work/build-coordinate-seven" BL=7 BH=32 BMH=1
cargo build --release --locked --manifest-path bintrain/Cargo.toml --bin bintrain
bin="$CARGO_TARGET_DIR/release/bintrain"
inference=(codec="$work/pieces.bin" contexts="$work/contexts.bin" d=2048 ls=12 previous=1 attfallback=1 attchannels=0)
# Rebuild the fit from training text, or initialize directly from the published
# frozen checkpoint. Both include the same warm start in blocks 3 through 7.
if [[ $arm == initialize ]]; then
    "$bin" "${inference[@]}" load="$p/coordinate-seven/frozen.bsz" repack="$out/template.ordinary"
    python "$p/fit_name_attention.py" "$out/template.ordinary" "$work" "$work/train.raw" "$out/control.ordinary" "$out/fitted.ordinary" --warm-output "$out/warm.ordinary"
    exit
fi
weights="$out/binwa_gate_2048_0_$arm.weights"
# The selector and copy fits start from the exact preceding checkpoint.
case "$arm" in
    selected)
        for base in frozen capped; do
            file="$out/binwa_gate_2048_0_$base.weights"
            [[ -f "$file" ]] || file="$p/verified-seven/$base.bmx"
            "$bin" "${inference[@]}" load="$file" repack="$out/$base.ordinary"
        done
        python "$p/select_body.py" "$out/frozen.ordinary" "$out/capped.ordinary" "$work/train.raw" \
            "$work/pieces.bin" "$work/contexts.bin" "$bin" "$out/selected.ordinary" --jobs 6
        "$bin" "${inference[@]}" load="$out/selected.ordinary" compact=1 mixedseed=1 repack="$weights" ;;
    query|mlp)
        file="$out/binwa_gate_2048_0_selected.weights"
        [[ -f "$file" ]] || file="$p/verified-seven/selected.bmx"
        "$bin" "${inference[@]}" load="$file" repack="$out/selected.ordinary"
        options=()
        if [[ $arm == mlp ]]; then options+=(--mlp); fi
        OPENBLAS_NUM_THREADS=2 python "$p/fit_copy_queries.py" "$out/selected.ordinary" "$work" \
            "$work/train.raw" "$out/$arm.ordinary" "${options[@]}"
        "$bin" "${inference[@]}" load="$out/$arm.ordinary" compact=1 mixedseed=1 repack="$weights" ;;
    *)
        extra=()
        case "$arm" in
            mean)
                python "$p/name_replay.py" "$work" "$work/train.raw" "$out/replay.bin"
                extra=(blockverify=8 verifyreplay="$out/replay.bin") ;;
            paired)
                python "$p/swap_replay.py" "$work" "$work/train.raw" "$out/swaps.bin"
                extra=(blockverify=12 verifyswaps="$out/swaps.bin") ;;
            contrast|capped|contrast-frozen)
                python "$p/swap_replay.py" "$work" "$work/train.raw" "$out/swaps.bin"
                extra=(trainswaps="$out/swaps.bin" blockverify=6)
                if [[ $arm != contrast ]]; then extra+=(opt=balanced opt_scope=blocks blockverify=4); fi
                if [[ $arm == contrast-frozen ]]; then extra+=(freezebody=1); fi ;;
            frozen) extra=(freezebody=1) ;;
            *) exit 2 ;;
        esac
        init="$out/warm.ordinary"
        if [[ ! -f "$init" ]]; then init="$p/verified-seven/frozen.bmx"; fi
        "$bin" "${inference[@]}" "${extra[@]}" corpus="$work/codes.bin" load="$init" softmix=.75 \
            softdict="$work/teacher/contexts.bin" softtargets="$work/teacher/targets.bin" \
            freezeemb=1 freezehead=1 rotateblocks=1 steps=98 bsz=12 valwindows=24 ev=14 \
            r0=.000018 rb=.00018 wmul=2.5 dec=6 rend=.15 threads=2 qkvbudget=1 \
            rankfallback=1 compact=1 mixedseed=1 seed=0 vk=lookup fitonly=1 name="$arm" out="$out"
        ;;
esac
for split in dev test confirm; do
    python "$p/score.py" --generate --tokens=96 "$bin" "$p/benchmark/$split.json" "$out/$arm-$split.json" "${inference[@]}" load="$weights"
done
python "$p/continuity.py" "$out/$arm-cont.json" "$bin" "${inference[@]}" load="$weights"
for split in test confirm; do
    name_suffix=names
    if [[ $split == confirm ]]; then name_suffix=fresh-names; fi
    python "$p/names.py" --manifest "$p/benchmark/$split.json" "$out/$arm-$name_suffix.json" "$bin" "${inference[@]}" load="$weights"
done
if [[ $arm == frozen || $arm == mlp ]]; then
    python "$p/score.py" "$bin" "$p/benchmark/audit.json" "$out/$arm-audit.json" "${inference[@]}" load="$weights"
    for split in test confirm; do
        python "$p/sample_names.py" "$p/benchmark/$split.json" "$out/$arm-$split-sampled.json" "$bin" "${inference[@]}" load="$weights"
    done
fi

if [[ $arm == mlp ]]; then
    for mode in on off; do
        python "$p/ablate_copy.py" "$out/mlp.ordinary" "$mode" "$out/$mode.ordinary"
        weights="$out/$mode.ordinary"
        python "$p/names.py" "$out/$mode-names.json" "$bin" "${inference[@]}" load="$weights"
        python "$p/names.py" --manifest "$p/benchmark/confirm.json" "$out/$mode-fresh-names.json" "$bin" "${inference[@]}" load="$weights"
        python "$p/score.py" "$bin" "$p/benchmark/audit.json" "$out/$mode-audit.json" "${inference[@]}" load="$weights"
    done
fi

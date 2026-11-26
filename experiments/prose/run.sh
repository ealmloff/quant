#!/usr/bin/env bash
# Run from repository root. WORK holds the raw corpus and generated tables.
set -euo pipefail
mode=${1:?word, seven, ranked-seven, or smooth-seven}; arm=${2:?learned or frozen}; work=${3:?work directory}
root=$(realpath experiments/prose)
work=$(realpath -m "$work")
case "$arm" in
    learned) freeze=0 ;;
    frozen) freeze=1 ;;
    *) exit 2 ;;
esac
export RUSTFLAGS='-C target-cpu=native'
case "$mode" in
    word)
        export BL=2 BH=4 BMH=2
        fit=(corpus="$work/train.raw" negatives=64 steps=6400 bsz=48 valwindows=32 ev=800 r0=.0015 rb=.06 dec=5 rend=.08 wmul=1.5)
        inference=(wordcodec="$root/word/pieces.bin" d=128 ls=1 gs=1 attchannels=12 previous=1 attfallback=1)
        d=128 ;;
    seven|ranked-seven|smooth-seven)
        export BL=7 BH=32 BMH=1
        fit=(corpus="$work/codes.bin" unaryinit="$work/targets.bin" rowshift=1 codecost=.0001 wmul=2.5 freezeemb=1 steps=48 bsz=4 valwindows=8 ev=8 r0=.000015 rb=.0009 headrate=.00001 dec=4 rend=.05 compact=1)
        inference=(contexts="$work/contexts.bin" codec="$root/word/pieces.bin" d=2048 ls=6.4 gs=2.3 attfallback=1)
        if [[ $mode == ranked-seven ]]; then
            fit+=(qkvbudget=1 rankfallback=1 steps=160 bsz=6 ev=20 valwindows=24 r0=.00018 dec=6 rb=.001 wmul=2 headrate=.00006)
            inference+=(attchannels=8 previous=1 gs=1.65 ls=2.75)
        elif [[ $mode == smooth-seven ]]; then
            teacher="$work/teacher"
            mkdir -p "$teacher"
            cp "$root/smooth-seven/training/contexts.bin" "$teacher/contexts.bin"
            zstd -qdf "$root/smooth-seven/training/targets.bin.zst" -o "$teacher/targets.bin"
            fit+=(qkvbudget=1 rankfallback=1 softdict="$teacher/contexts.bin" softtargets="$teacher/targets.bin" softmix=.95 freezeemb=0 freezehead=1 r0=.000045 rb=.0004 steps=96 bsz=4 ev=16 valwindows=16)
            inference+=(attchannels=4 previous=1 gs=2.25 ls=3.4)
        fi
        d=2048 ;;
    *) exit 2 ;;
esac
export CARGO_TARGET_DIR="$work/build-$mode"
cargo build --release --locked --bins --manifest-path bintrain/Cargo.toml
bin="$CARGO_TARGET_DIR/release/bintrain"
if [[ $mode != word && ! -f "$work/targets.bin" ]]; then
    cp "$root/word/pieces.bin" "$work/pieces.bin"
    "$CARGO_TARGET_DIR/release/prose_prepare" "$work/train.raw" "$work" 31733
fi
out="$work/$mode"
"$bin" "${fit[@]}" "${inference[@]}" rule=gate fan=1 hx=0 pinit=1 threads=2 vk=lookup fitonly=1 seed=0 freezebody="$freeze" name="$arm" out="$out"
weights="$out/binwa_gate_${d}_0_${arm}.weights"
for split in dev test; do
    python3 "$root/score.py" --generate "$bin" "$root/benchmark/$split.json" "$out/$arm-$split.json" "${inference[@]}" load="$weights"
done
python3 "$root/continuity.py" "$out/$arm-cont.json" "$bin" "${inference[@]}" load="$weights"

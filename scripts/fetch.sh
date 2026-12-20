#!/usr/bin/env bash
# The model without Python: data/<MODEL>/ as the Bend programs read it, from the repository's prepared/ files and the
# weights downloaded at the pinned revision. Needs curl and sha256sum, no venv.
#
#   scripts/fetch.sh                      SmolLM2-135M (270 MB down)
#   MODEL=smollm2-360m scripts/fetch.sh   any model of reference/models.py
#
# prepared/ holds what reference/prep.py writes from the model's config.json and tokenizer.json (cfg.txt, the
# tokenizer tables merges_num.txt and perm.txt, the same for the six models, and w/st.txt, where each tensor starts in
# model.safetensors); `make check` compares it with prep.py's output. The weights are the Hub's model.safetensors,
# checked by the SHA256 its revision lists. What it gives is enough for demo/gen.bend, demo/hello.bend and `make
# bench`; `make check` still needs `make setup prep` (the oracles are Python).
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-smollm2-135m}

# model: repository, revision (reference/models.py's), model.safetensors's SHA256 at that revision and config.json's
# (taken from prep.py's downloads at that revision, 2026-12-19); tokenizer.json is the same file for the six models
case "$MODEL" in
  smollm2-135m)          REPO=HuggingFaceTB/SmolLM2-135M;          REV=93efa2f097d58c2a74874c7e644dbc9b0cee75a2; SHA=80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1; CFG=1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843 ;;
  smollm2-360m)          REPO=HuggingFaceTB/SmolLM2-360M;          REV=f8027fd0eaeea54caa13c31d31b9fdc459c38b49; SHA=7aaff6661428bed033abba9522bec81938678642cca3181fe752b6ca9e1e540f; CFG=34f7801487078de7e434e19162c497e5cc6ff397080e40e8586627cb68a5168a ;;
  smollm2-1.7b)          REPO=HuggingFaceTB/SmolLM2-1.7B;          REV=effd688a12921b4cc83e3312b6feb579f70f9c71; SHA=1193528982f4ac0c0b707ce36fd7dc03a0ef6f3e1a432deb886dce2e90c300c0; CFG=33397f6af8090f7290f27ce6fb1cd23a95fd0915a5c648dfd10b6002aaf7fc48 ;;
  smollm2-135m-instruct) REPO=HuggingFaceTB/SmolLM2-135M-Instruct; REV=12fd25f77366fa6b3b4b768ec3050bf629380bac; SHA=5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c; CFG=8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a ;;
  smollm2-360m-instruct) REPO=HuggingFaceTB/SmolLM2-360M-Instruct; REV=a10cc1512eabd3dde888204e902eca88bddb4951; SHA=e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e; CFG=224f72354f10d617a359cc82ad15a3c96e866b9b2ffadb81997eeea9e88e22ee ;;
  smollm2-1.7b-instruct) REPO=HuggingFaceTB/SmolLM2-1.7B-Instruct; REV=31b70e2e869a7173562077fd711b654946d38674; SHA=f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8; CFG=994f50b16abb4ae00880baefe03c10260b5bd608d2bf586f7056ca05a534feea ;;
  *) echo "MODEL=$MODEL: expected one of reference/models.py's"; exit 2 ;;
esac

TOK=9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c

# one file of the model's repository at its revision into hf/, unless it is there with its SHA256
get() {
  local name=$1 sha=$2 f=$D/hf/$1
  if [ -f "$f" ] && echo "$sha  $f" | sha256sum -c --status -; then
    echo "$f: already there"
  else
    echo "$MODEL: downloading $name at $REV"
    curl --proto '=https' --tlsv1.2 -fL --retry 3 --progress-bar -o "$f.part" "https://huggingface.co/$REPO/resolve/$REV/$name"
    echo "$sha  $f.part" | sha256sum -c --status - || { echo "SHA256 mismatch for $REPO@$REV $name"; rm -f "$f.part"; exit 1; }
    mv "$f.part" "$f"
  fi
}

D=data/$MODEL
mkdir -p "$D/hf" "$D/w"
cp prepared/"$MODEL"/cfg.txt "$D/cfg.txt"
cp prepared/"$MODEL"/st.txt "$D/w/st.txt"
cp prepared/tokenizer/merges_num.txt prepared/tokenizer/perm.txt "$D/"

# config.json and tokenizer.json too (2 MB), so that `make check-prep` can write prepared/'s files again in Bend
get config.json "$CFG"
get tokenizer.json "$TOK"
get model.safetensors "$SHA"
echo "$D ready: bend demo/gen.bend -o gen && ./gen $D \"Once upon a time\" 32"

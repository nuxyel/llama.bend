"""Llama 3's tokenizer in Bend (llama/tok3.bend, through demo/tok3.bend) against `tokenizers`, for the model MODEL
(llama3.2-1b; its data/<MODEL>/vocab3.txt from reference/prep.py).

  MODEL=llama3.2-1b reference/.venv/bin/python reference/test_tok3.py <compiled tok3>

Encoding: test_tok.py's fixed texts, every line of this repository's README and 600 random texts drawn from an
alphabet that holds each class the regex tells apart (letters of several scripts, numbers of several scripts, other
characters, whitespace of every kind, \\r and \\n, the apostrophe's contractions in either case), the ids of each
equal to `tokenizers`' (no special tokens). Decoding: 1,500 random id sequences (special ids among them, which are
left out, and pieces of multibyte characters, which become U+FFFD), the text equal to `tokenizers`' decode with
skip_special_tokens.
"""
import os, random, subprocess, sys, tempfile, time
from tokenizers import Tokenizer

from models import D, HF, ROOT
from test_tok import CASES

EXE = sys.argv[1]
SEED = 20261220
ALPHABET = (
    list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") * 3
    + list(" " * 20 + "\n" * 6 + "\r\t\x0b\x0c")
    + list(".,;:!?'\"()[]{}<>-_=+*/\\|@#$%^&~`")
    + ["'s", "'S", "'t", "'re", "'RE", "'ve", "'m", "'ll", "'LL", "'d", "'D", "'x", "'ſ"]
    + list("éãçüßøñÆœ漢字かなカナ한국어Привет𝔘ſK")
    + list("٣٤٥१२३½①Ⅻ４５²")
    + list("€£¥₹°µ§¶©®™•…†‰«»¿¡😀🎉👍🏽‍❤️́̀")
    + list("  　 \u0085\x1c\x1d\x1e\x1f\x00")
)


def run(args, text):
    with tempfile.NamedTemporaryFile("wb", delete=False) as f:
        f.write(text)
        path = f.name
    try:
        t0 = time.time()
        r = subprocess.run([EXE, D] + args + [path], capture_output=True, cwd=ROOT)
        return r, time.time() - t0
    finally:
        os.unlink(path)


def main():
    hf = Tokenizer.from_file(os.path.join(HF, "tokenizer.json"))
    rnd = random.Random(SEED)
    rand = ["".join(rnd.choice(ALPHABET) for _ in range(rnd.randint(1, 60))) for _ in range(600)]
    readme = [l for l in open(os.path.join(ROOT, "README.md"), encoding="utf-8").read().split("\n") if l]
    texts = [t for t in CASES + readme + rand if "\x00" not in t]
    failures = 0
    r, dt = run([], b"".join(t.encode("utf-8") + b"\x00" for t in texts))
    got = r.stdout.decode("utf-8").split("\n")[:len(texts)]
    bad = 0
    for t, line in zip(texts, got + [""] * (len(texts) - len(got))):
        want = hf.encode(t, add_special_tokens=False).ids
        mine = [int(x) for x in line.split()]
        if mine != want:
            bad += 1
            if bad <= 5:
                print(f"  DIFF {t!r}\n    bend: {mine[:20]}\n    want: {want[:20]}")
    failures += bad
    print(f"{'ok  ' if not bad else 'ERROR'} encode: {len(texts) - bad} of {len(texts)} texts the same ids "
          f"({len(CASES)} fixed, {len(readme)} README lines, {len(rand)} random; {dt:.1f} s)")
    # decoding
    seqs = []
    for _ in range(1500):
        n = rnd.randint(1, 12)
        seqs.append([rnd.choice([rnd.randrange(128000), rnd.randrange(128000), rnd.randrange(256), rnd.randrange(128000, 128256)])
                     for _ in range(n)])
    r, dt = run(["--decode"], "".join(" ".join(map(str, s)) + "\n" for s in seqs).encode())
    outs = r.stdout.decode("utf-8").split("\x00\n")
    bad = 0
    for s, out in zip(seqs, outs + [None] * (len(seqs) - len(outs))):
        want = hf.decode(s, skip_special_tokens=True)
        if out != want:
            bad += 1
            if bad <= 5:
                print(f"  DIFF decode {s}\n    bend: {out!r}\n    want: {want!r}")
    failures += bad
    print(f"{'ok  ' if not bad else 'ERROR'} decode: {len(seqs) - bad} of {len(seqs)} id sequences the same text ({dt:.1f} s)")
    print("FAILURES:", failures)
    sys.exit(1 if failures else 0)


main()

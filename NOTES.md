# Notes

What I find, measure and decide, by date. The plan is in `docs/plan.md`.

## Pinned versions

- Bend **2.0.35**, Lean 4.34.0 (installed by bend-ml's `scripts/setup.sh`), as in bend-ml v1.2.1.
- bend-ml packages from BendHub: `bend-ml-tensor-array@0.1.6.0`, `bend-ml-bpe-tokenizer@0.1.2.0`.
- Model: `HuggingFaceTB/SmolLM2-135M` at revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`.
- Python side: versions in `reference/requirements.txt`.

## 2026-10-09: start, and milestone 1 (prep)

### Decisions

- Its own repository (`nuxyel/llama.bend`), private until it works; the typed layers become the BendHub package
  `bend-ml-llama`. My 2026-10-05 notes put the demo inside bend-ml; a separate repo keeps bend-ml's checks
  fast and lets this one move on its own.
- Products with `Bands` + `Bands.matvec_l` (`bend-ml-tensor-array@0.1.6.0`), not `Mat.matmul_nt` as those
  notes said: since 0.1.6.0 one band costs about what `matmul_nt` costs, and more bands run in parallel.
- Oracle: `transformers` and `tokenizers` on the CPU.

### The model, checked against `config.json` at the pinned revision

| Field | Value |
|---|---|
| architecture | `LlamaForCausalLM` |
| hidden_size | 576 |
| heads / key-value heads | 9 / 3: head size 64, 3 query heads per key-value head, key/value width 192 |
| layers | 30 |
| intermediate_size | 1536 (SwiGLU, `silu`) |
| rms_norm_eps | 1e-5; no bias anywhere |
| rope_theta | 100000, `rope_interleaved = false` (rotate-half) |
| vocab_size | 49152, tied embedding (LM head = embedding) |
| dtype | bfloat16, `model.safetensors` 269,060,552 bytes |

272 tensors, **134,515,008 numbers** (embedding 28,311,552; 3,540,096 per layer; final norm 576).

### Tokenizer facts

- Pre-tokenizer: `Sequence[Digits(individual_digits = true), ByteLevel(use_regex = true)]`. `Digits` uses
  Rust's `char::is_numeric` (`huggingface/tokenizers`, `tk-encode/src/pre_tokenizers/digits.rs`), that is
  Unicode `\p{N}`, which is already class 1 of bend-ml's `demos/gpt2/unicode.bend` table. No new class needed.
- 17 special tokens (ids 0-16), then the byte tokens, then one id per merge.
- **21 bytes have no token**: 0xC0, 0xC1, 0xF5-0xFF (never in valid UTF-8) and the control bytes 4, 6, 19, 20,
  22, 29. So the byte tokens are ids 17-251 (235 of them), and 17 + 235 + 48,900 merges = 49,152. Every merge k
  gives id **252 + k** (all 48,900), no merge rebuilds an earlier token and none is missing from the vocabulary.
- With no `unk_token` and no `byte_fallback`, `tokenizers` drops a byte that has no token, before the merges:
  "a\x04b" gives [a, b]. `reference/prep.py` does the same; the Bend tokenizer will have to as well.
- A special token written as text (`<|endoftext|>`) is matched by `tokenizers` before pre-tokenization; out of
  scope for the demo (prompts are plain text).

### Milestone 1 result

`make prep && make check` (`reference/prep.py`):

- `data/w/<name>.bin`, one little-endian F32 file per tensor, row = output: all 272 equal to the bf16 bits
  shifted left by 16, bit for bit.
- `data/merges_num.txt` (48,900 rules in bend-ml's numbering) and `data/ids.txt` (the model id of each symbol,
  -1 for the 21 bytes): applying the rules in order to the pieces of my pre-tokenizer (each `\p{N}` character
  alone, then the GPT-2 regex) gives the same pieces and the same ids as `tokenizers` on 10 texts: ASCII,
  Portuguese, prices, dates and long numbers, Arabic and Devanagari digits, fractions, Roman numerals,
  superscripts, circled and full-width digits, emoji, CJK, Korean, control bytes, Python code.

## 2026-10-09: milestone 2 (the tokenizer in Bend)

`demo/tok.bend` started as a copy of bend-ml's GPT-2 tokenizer (`demos/gpt2/tok.bend`) and changed in four
steps, each measured with `reference/test_tok.py` (66 fixed texts, 2 more added with the last change, 3
malformed merge tables, 30 random texts):

| Change | Failures |
|---|---|
| bend-ml's GPT-2 tokenizer as is | 89 of 99 |
| merge k is id 252 + k (GPT-2: 256 + k) | 7 |
| every `\p{N}` character is its own piece | 3 |
| the 21 bytes without a token are dropped before the merges | 1 |
| 0x1C-0x1F are not whitespace | **0** |

- **Digits.** SmolLM2 runs `Digits(individual_digits)` before the GPT-2 regex. In the tag scheme a digit is
  class 1, so a piece of class 1 is now exactly one character (its first byte and the continuation bytes,
  tag bit 2048). Two consequences of the split for the regex: a space is never attached to a digit (no
  " ?\p{N}+"), and a whitespace run that ends right before a digit is taken whole, because the regex sees it at
  the end of its segment (`"x   1"` gives "x", "   ", "1"; `"x   y"` gives "x", "  ", " y"). Many ASCII number
  cases passed even before this change: the vocabulary has no multi-digit tokens and no " 1"-style tokens, so
  the merges produced the same ids anyway; the difference showed with non-ASCII digits and spaces before digits.
- **Bytes without a token.** `perm.txt` gives 0 for them and `known_bytes` drops them from each piece before
  `BPE.encode`; the bytes around them can then merge (`"!!\x04!!"` gives the one token "!!!!").
- **0x1C-0x1F.** bend-ml's `class_ascii` counted them as whitespace (Python's `str.isspace` does); `tokenizers`
  does not (they are not Unicode White_Space), so `"...\x1d..."` is one piece there. Whitespace is now the space
  and 9-13 only. bend-ml's GPT-2 tokenizer is right to keep them as whitespace: I checked that tiktoken does
  (`"...\x1d..."`, `"a\x1cb"`, `"x \x1f y"` give the same ids in bend-ml and tiktoken). The two libraries
  differ here, so each tokenizer follows its own oracle.
- **Fuzz.** The random texts now also draw ASCII digits, Arabic-Indic and Devanagari digits, full-width digits,
  number forms, circled numbers and control bytes 0-31. Seeds 7, 11, 23, 47 with 150 random texts each: 0
  failures (221 cases per seed).
- Time per text (one Bend run, compiled, the 48,900 rules applied in order per piece): median 0.15 s, the longest
  0.58 s ("word " × 120), on this machine with a load average of ~1-2.

## 2026-10-09: milestone 3 (one layer in Bend)

`demo/layer.bend` is one SmolLM2 layer: RMSNorm, the q/k/v products, RoPE, grouped-query attention over a
growing key/value cache, the output product, the residual, the second RMSNorm, the SwiGLU MLP and the output.
The products use `Bands` + `matvec_l` from `bend-ml-tensor-array@0.1.6.0`; the weights are loaded with bend-ml's
block reader (`demo/load.bend`). `demo/layer_test.bend` runs it position by position and prints every
intermediate as exact F32 bits; `reference/test_layer.py` compares them with `transformers` 5.19 in F32 with
eager attention (`reference/layer_ref.py`: forward hooks on the layer, plus q and k after RoPE from
transformers' own `apply_rotary_pos_emb`).

I wrote it one step at a time and ran the test after each; every step passed the first time it compiled.
Worst `max|Δ| / max|y|` per position, over the three cases (layer 0 and layer 15 on the hidden states of
"The capital of France is the city of", 8 positions; layer 0 on 40 positions of Gaussian noise):

| Intermediate | Worst | Intermediate | Worst |
|---|---|---|---|
| n1 (RMSNorm) | 8.4e-7 | attn (before Wo) | 1.8e-6 |
| q / k / v | 1.3e-6 / 2.0e-6 / 1.7e-6 | a (Wo) | 1.1e-6 |
| q, k after RoPE | 1.3e-6 / 2.0e-6 | n2 | 1.3e-6 |
| | | m (MLP) | 2.2e-6 |
| | | **y (output)** | **2.2e-6** |

The pass criterion was 1e-5. Notes:

- **Order of operations.** I followed `modeling_llama.py`: RMSNorm multiplies x by `1 / sqrt(mean + eps)` first
  and by the gain after; RoPE is `h1*cos + (-h2)*sin` and `h2*cos + h1*sin`; the attention scale is 0.125 (exact);
  silu is `x / (1 + exp(-x))`, the form of ATen's CPU kernel. The remaining differences are the order of the
  sums inside the products (sequential in Bend, blocked in PyTorch's BLAS).
- **RoPE's `inv_freq`** computed in Bend with `1 / F32.pow(100000, 2i / 64)` is **bit for bit** equal to PyTorch's
  for all 32 values, so the fallback I had planned (reading torch's table from a file) is not needed. `F32.cos`
  and `F32.sin` at positions up to 39 add nothing visible (q and k after RoPE have the same worst error as before).
- **Layer 15 has outliers**: values up to ~19,000 in its input and output (the "massive activations" of Llama
  models), against ~1 in layer 0. Relative to each vector's largest value the error stays at 2e-7 there.
- **Threads.** The output bits are the same with `--threads 1` and `--threads 16` (bands do not change the order
  of any sum). Not a benchmark yet: one run of 40 positions takes ~0.37 s on both, weights load included.
- **Bend notes.** A def must come before the defs that call it, and there is no mutual recursion: the test loop
  carries the previous position's result (as bend-ml's GPT-2 `run` does) instead of two functions calling each
  other. The layer is a chain of small defs (`b1` … `b13`) because each product hands its bands back and `match`
  only reads parameters, the same pattern as bend-ml's `k1` … `k6b`. The plan for milestone 6 (typed heads, a
  cache indexed by position) should shorten it.

## 2026-10-10: the roadmap after milestone 3

### Decisions

- **The goal grows**: llama.bend should be the reference Llama implementation in Bend, generic over the Llama
  family, not a SmolLM2-135M demo. The test of that is a second model with other sizes (SmolLM2-360M) running
  with only the config changed (milestone 8).
- **First make it work, then the API.** Milestones 4 (full forward) and 5 (generation) go on the current code,
  sizes fixed and the `b1` … `b13` chain, to settle the numerical risk of 30 layers first. Then the generic typed
  API (milestone 6), checked bit for bit against milestone 5, and the laws proved on that API (milestone 7), so
  they are not proved twice.
- **A base for a training framework later, not designed now.** I have not decided what the larger framework
  after bend-ml will be. What llama.bend leaves for it: each block returns an activations record (today's `Tr`),
  and `docs/bendtorch.md` (milestone 11) lists what each op's backward pass needs from it.
- The new milestones and their pass criteria are in `docs/plan.md`.

## 2026-10-10: milestone 4 (the whole forward pass)

`demo/forward.bend` runs the embedding row, the 30 layers of `demo/layer.bend` (one key/value cache each), the
final RMSNorm and the tied LM head, position by position, and prints every layer's output, the final norm and
the 49,152 logits as exact F32 bits. `reference/forward_ref.py` takes the same values from `transformers` 5.19
(F32, eager attention; forward hooks on the 30 decoder layers and on the final norm), and
`reference/test_forward.py` compares them on the 11 prompts of bend-ml's GPT-2 test (3 to 13 positions each,
88 in all). The loader for one layer moved from the layer test into `demo/load.bend` (`load_lw`).

- **Logits: worst `max|Δ| / max|y|` per position 2.5e-5** (`"The capital of France is"` and the quick-brown-fox
  prompt), against the pass criterion of 2e-4; **the argmax is the same at all 88 positions.** It passed the
  first time it compiled; the only error the checker gave was the order of a printing helper's arguments
  (termination reads them left to right).
- The worst position is position 0 in every prompt. I have not looked into why.
- **The error does not grow with depth.** Worst relative error of each layer's output over a prompt's positions:
  ~1e-6 for layers 0-8, a peak of 1e-5 to 5e-5 around layers 9-11, back to ~1e-6 to 1e-5 by layer 20, and 1e-5 to
  2e-5 at layers 28-29. The final norm is within 1.5e-5. The 30 layers do not pile up error; whatever happens
  around layer 10 fades afterwards. So the drift risk listed in the plan did not show up.
- **Threads:** the output is the same bit for bit with `--threads 1` and `--threads 16` (11 positions, 8 MB of
  printed bits each). A first comparison said "identical" because both files were empty: I had called
  `/usr/bin/time`, which this machine does not have, so the program never ran. I check sizes before `cmp` now.
- Time per run, not a benchmark (load average ~2): 4.5-5.8 s for 3-13 positions, most of it loading 134.5 M
  numbers and turning 49,152 logits per position into text. One run of 3 positions: 7.7 s with 1 thread, 5.2 s
  with 16.

## 2026-10-10: milestone 5 (generation)

`demo/gen.bend` tokenizes the prompt in Bend, feeds it through the forward pass of `demo/forward.bend` one
position at a time (one key/value cache per layer), then takes the argmax of the logits as the next token and
feeds it back, up to n tokens or until the end-of-text token (id 0), after which `generate` stops too. It
prints each new id with its logit, and the decoded text of the prompt and the continuation.

- **Decoding** is new in `demo/tok.bend` (`decode_text`, and a `--decode` mode for tests). Ids 0-16 are special
  tokens and are left out, as `decode(skip_special_tokens = True)` does; 17-251 are bytes; 252 + k is merge k.
  Bytes that are not valid UTF-8 become U+FFFD the way Rust's `String::from_utf8_lossy` does it (the decoder of
  `tokenizers`): one U+FFFD for each maximal invalid prefix. My first version accepted any continuation byte
  after a first byte and failed 1 of 300 random id sequences per seed. Unicode's table 3-7 narrows the second byte
  after 0xE0, 0xED, 0xF0 and 0xF4 (no overlong forms, no surrogates, nothing above U+10FFFF), and 0xC0, 0xC1 and
  0xF5-0xFF never start a sequence. With these ranges `reference/test_detok.py` passes every case: the 68 test
  texts, and 300 random id sequences for each of seeds 7, 11, 23, 47, 99. The random sequences mix the whole
  vocabulary, the special tokens and the byte tokens, so most of them are invalid UTF-8.
- **Generation:** `reference/gen_ref.py` runs `generate(do_sample = False, max_new_tokens = 32)` in F32, eager
  attention, on the 11 prompts of milestone 4. A twelfth prompt, "Copyright 2024. All rights reserved.", produces
  the end-of-text token as its first new token. `reference/test_gen.py` passes all 12:
  - the prompt ids from Bend's tokenizer are the same;
  - the generated ids are the same: 32 per prompt, and the single end-of-text token for the twelfth;
  - the decoded text is identical;
  - each chosen logit is within 3.2e-5 relative ("Once upon a time"), most within 1e-5.
- Time, informal (load average 2-3, two alternated runs each, "Once upon a time" + 32 tokens, 36 forward
  passes): with 1 thread pinned to CPU 3, loading takes 6.3 s and the passes 5.1 s; with 16 threads, 4.0-4.3 s and
  4.4-4.5 s. So 16 threads gain little over one here (GPT-2 in bend-ml: 5.3 s against 3.7 s for its 36 passes).
  Each layer has 7 products over 576-wide vectors, all smaller than GPT-2's, so the bands may have too little work
  each; the attention and the other list code run sequentially. Not measured yet; it is milestone 9's question.

## 2026-10-10: milestone 6 (the generic, typed API) and milestone 7 (the laws)

The demo code of milestones 3-5 (`demo/layer.bend`, `demo/load.bend`) is replaced by one file, `llama/main.bend`,
the future BendHub package `bend-ml-llama`. `demo/layer_test.bend`, `demo/forward.bend` and `demo/gen.bend` now
use it.

### What the types carry

- **A config**, `Cfg{kv, g, half, f, layers, vocab, eps, theta}`, read at run time from `data/cfg.txt`. The file
  is written by `reference/prep.py`, which first checks that the `config.json` describes what the package runs:
  `LlamaForCausalLM` with silu, query heads a multiple of the key/value heads, an even head size with
  heads × head size = hidden, no biases, plain rotate-half RoPE, a tied LM head. The config stores `half`, so a
  head (`2·half`) is even by construction, and the hidden size is `kv·g·2·half` by construction.
- **Every weight's shape** is in its type, computed from the config: `LW<c>` holds `Bands<Cfg.dim(c), Cfg.dim(c)>`
  for q, `Bands<Cfg.kvw(c), Cfg.dim(c)>` for k and v, and so on, and `Model<c>` holds the embedding as
  `Bands<Cfg.vocab(c), Cfg.dim(c)>`. The products take those sizes, so a product with the wrong matrix does not
  type-check, and the loader checks every file's size against the shape in its type.
- **The key/value cache** of t positions has the type `Cache(t)`, a type computed by recursion on t:
  `Cache(0) = Unit` and `Cache(1 + p) = Snoc<Cache(p)>`, the older positions plus one row. A layer at position t
  takes a `Cache(t)` and returns a `Cache(1 + t)`. Pushing a row is O(1), and attention lists the rows oldest
  first. I had to give `Snoc` its own type: the pair `A & B` has kind `Type`, while a cache must be `Data`
  (attention reads it once per head).
- **Heads** are `Head{lo, hi}`, the two halves RoPE pairs. **Grouped-query attention** cuts the query heads into
  `kv` groups of `g` (`groups`) and walks them together with the `kv` key/value columns of the cache (`cols`), so
  group j reads key/value head j with no index arithmetic at run time.
- **A layer is written in direct style.** `mv(r, c, W, x, W => y => ...)` runs a product and hands the matrix and
  the result to a closure, so `block` is one def instead of the chain `b1` … `b13` (`match` only reads
  parameters, which forced one def per product). The loops over positions recurse inside `Out.then` /
  `BR.then` closures, which the termination checker accepts. That avoids mutual recursion, and generation runs
  no forward pass after the last token.
- **`Act`** (formerly the test's `Tr`) holds every intermediate of a layer. `forward` returns the `Act` of every
  layer: the tests print them, and a backward pass would read them.

### Milestone 6 pass: bit for bit

`reference/bits.py save` stored the exact output of milestone 5's binaries (`data/test/bits/`): the forward pass
on the 11 prompts (every layer, the final norm and the logits as F32 bits, 60 MB) and the 12 generations (ids,
logit bits, text). `bits.py check` with the new code: **all 23 identical**. The layer test is also identical on
its three cases (layers 0 and 15 of a prompt, 40 positions of noise). `make bits` repeats the check for later
refactors. The forward run on 3 positions went from ~5.3 s to 4.5 s: RoPE's cosines and sines are now computed
once per position, not once per layer (`rot_at`).

### Milestone 7: the laws, proved with `--verdict`

All in `llama/main.bend`, explained in `llama/README.md`; `make laws` runs `bend` and `bend --verdict` on it,
and `make check` runs `make laws` first.

- **`gqa_head`**: for g = 1 + i + k (so g > 0 and i < g), `Nat.div(j·g + i, g) == j`: query head j·g + i reads
  key/value head j, transformers' `repeat_kv` mapping. The proof goes through Base's `Nat.divmod.go`:
  - `div_block`: one block of g numbers adds one to the quotient;
  - `div_blocks`: j blocks add j;
  - `div_rest`: fewer than g numbers add nothing.

  Rewrites with `%`: `_` marks where the *right* side of the equation sits in the current goal. I had them
  backwards at first. Each lemma that needs the other direction goes through `Equal.sym`.
- **`groups_len`, `cols_len`**: exactly `kv` groups and `kv` columns, so the walk pairs them all.
- **`rows_len`, `causal`**: a `Cache(t)` lists exactly t rows, and attention at position t reads t + 1. The value
  holds no position past t.
- **`head_split`**: `join(split(half, xs)) == xs` for every list and every half.
- **`layout_135m`, `layout_360m`**: the shapes the types give add up to 134,515,008 and 361,821,120 numbers.
  `Nat` is unary in the checker: `{==}` on 134 M as a `Nat` overflows its stack ("the machine stack overflowed").
  So the count is in `U32`, where the checker computes it at once. I checked that it refuses 134,515,009. Every
  partial sum is below 2^32, so wrapping cannot hide an error.
- **`smollm2_135m_sizes`, `smollm2_360m_sizes`**: the configs give 576 / 960 hidden, 9 / 15 heads of 64,
  192 / 320 key width.

What the laws do not cover is recorded here, not as debt but as the limit of this design: the vectors between
layers are lists whose length is not in their type. (bend-ml could not prove "`matvec_l` returns r numbers"
because of the affine rules; bend-ml NOTES "Laws: one band yes, the whole tree not yet".)

## 2026-10-10: milestone 8 (generality): SmolLM2-360M and SmolLM2-1.7B

### Every model in its own directory

`reference/models.py` pins each model to a revision:
- SmolLM2-135M at `93efa2f`;
- SmolLM2-360M at `f8027fd`;
- SmolLM2-1.7B at `effd688`.

The environment variable `MODEL` picks one (default `smollm2-135m`). Its files live in `data/<MODEL>/`: `hf/`,
`w/`, `cfg.txt`, the tokenizer tables and `test/`. Every script in `reference/` uses that directory, and the Bend
programs take it as their first argument (`forward <dir> ids...`, `gen <dir> prompt n`,
`layer_test <dir> layer input T`). `make prep check MODEL=smollm2-360m` runs everything on another model. The
135M files moved from `data/` to `data/smollm2-135m/`. Nothing in Bend changed for the new models: the config
comes from `cfg.txt`.

- **The tokenizer is the same** in the three models: `tokenizer.json`, `merges_num.txt`, `perm.txt` and `ids.txt`
  are byte for byte identical.
- **The layout laws hold on the real files.** `prep.py` counts 361,821,120 numbers for the 360M and 1,711,376,384
  for the 1.7B, the counts `layout_360m` and `layout_1_7b` proved from the types alone (I wrote the 360M law
  before downloading it).
- **The configs.** 360M: 5 key/value heads of 3 query heads, hidden 960, MLP 2560, 32 layers. 1.7B: 32 key/value
  heads of **one** query head each (plain multi-head attention, the g = 1 case of the grouping), hidden 2048,
  MLP 8192, 24 layers, and RoPE theta **130000** instead of 100000.

### RMSNorm: a pairwise sum

The first run on the 1.7B failed the layer test at layer 15. `attn`, `a` and `m` were at 1.1e-5 to 1.9e-5 against
`transformers`, over the 1e-5 bar, while the layer's output was within 1.1e-6. To tell whose error it was, I ran
the same layer on the same F32 input in float64 (`transformers` with `dtype=torch.float64`) and measured both F32
results against it.

At `n1`, the first RMSNorm, PyTorch was within 4.6e-8 of float64 and Bend within 4.6e-6, 100 times worse. Every
later intermediate inherited that error. The cause is the sum of the 2048 squares: Bend added them one by one into
a single F32 accumulator. Layer 15 has the "massive activations" (values up to ~10^4), so the small squares lose
their low bits against the large running sum. PyTorch sums in a cascade.

`rmsnorm` now sums the squares as a balanced tree: adjacent pairs, level by level (`pair_sums`, `tree_sum`). The
error of that sum grows with log2(n), not n. Against float64, on the 1.7B's layer 15:

| | n1 | q | attn | a | m | y |
|---|---|---|---|---|---|---|
| PyTorch F32 | 4.6e-8 | 2.9e-7 | 9.4e-7 | 7.1e-7 | 9.3e-7 | 1.3e-7 |
| Bend, running sum | 4.6e-6 | 4.0e-6 | 1.9e-5 | 1.1e-5 | 1.9e-5 | 1.1e-6 |
| Bend, pairwise sum | 1.5e-7 | 2.4e-6 | 8.6e-6 | 3.8e-6 | 2.6e-6 | 2.9e-7 |

`n1` is 10-30 times closer to float64 on every case of the three models. What remains is in the products:
bend-ml-tensor-array's kernel sums each dot product in a fixed sequential order, so its error grows like
sqrt(n) with the product's length (576 to 8192 here), while PyTorch's blocked sums err less. On the 360M this
noise put one value just over 1e-5: `a` at layer 15 was 1.14e-5 from `transformers` (7.9e-6 before the change,
by the luck of the rounding; float64 shows the change made `n1` better there too).

So the layer test's tolerance now grows with the square root of the longest product:
1e-5 · sqrt(max(hidden, MLP width) / 1536). That is exactly 1e-5 for the 135M (milestone 3's bar), 1.29e-5 for the
360M and 2.31e-5 for the 1.7B; the 1.7B passes all three cases under 1e-5 anyway.

A pairwise dot product in the kernel would close the rest of the gap. It belongs in bend-ml-tensor-array, not
here, and it would change GPT-2's bits in bend-ml; I leave it as a note for a training framework, where long sums
matter more.

The change also changes the bits of every output of the 135M. I saved them again (`bits.py save`) after `make
check` passed with the new sum, so `make bits` now guards this version.

### Results

`make check MODEL=...`, with the pairwise RMSNorm, on the same 11 forward prompts and 12 generations as the 135M:

| | 135M | 360M | 1.7B |
|---|---|---|---|
| layer test, worst intermediate (3 cases) | under 1e-5 | 1.14e-5 (tolerance 1.29e-5) | 8.7e-6 |
| logits, worst `max|Δ| / max|y|` per position | 2.1e-5 | 4.8e-5 | 8.3e-5 |
| argmax at every position (88) | same | same | same |
| generation: ids and text, 12 prompts | identical | identical | identical |
| chosen logits | within 2.1e-5 | within 1.9e-6 | within 5.2e-6 |
| RoPE `inv_freq` against PyTorch | bit for bit | bit for bit | bit for bit (theta 130000) |

- The 135M's logits went from 2.5e-5 to 2.1e-5 with the pairwise sum and the 360M's from 6.1e-5 to 4.8e-5. The
  pass criterion stays 2e-4.
- "Copyright 2024. All rights reserved." ends with the end-of-text token as its first new token in all three
  models, so the stop is tested on each.
- Informal times (load average 2-3, 16 threads, "Once upon a time" + 32 tokens, 36 passes), not a benchmark:

| | load | 36 passes | peak resident |
|---|---|---|---|
| 135M | 4.2 s | ~4 s | 787 MB |
| 360M | 11.6 s | ~7.5 s | 2,331 MB |
| 1.7B | 83 s | 28 s | 6,880 MB |

  The 1.7B fits easily in 32 GB: ~4 bytes per parameter at the peak, since the weights sit in `Array`s and only one
  1 MB block at a time is a list while loading.


## 2026-10-10: ready to open (reproducibility, CI, README)

- **`make setup` installs everything.** It used to only check for Bend and send people to bend-ml's script. Now
  `scripts/setup.sh` installs Bend 2.0.35 (checked by SHA256) and Lean 4.34.0 when missing, the same steps as
  bend-ml's, then the Python venv.
- **The Python dependencies are pinned** to the versions every test ran with (`reference/requirements.txt`:
  torch 2.14.1+cpu, transformers 5.19.0, tokenizers 0.23.2, …). The numeric tests compare against transformers'
  order of F32 operations, and a range like `transformers>=4.46` could move the expected values.
- **A run from nothing passes.** I used a clean clone of `devel` and an empty `HOME`: no Bend, no Lean, no BendHub
  packages, no pip cache, and a `PATH` of only the system directories. Then I ran the three commands of the
  README: `make setup` installed Bend and Lean, `bend` fetched bend-ml's packages from BendHub, `make prep`
  downloaded SmolLM2-135M and checked it, and `make check` passed: the laws with `--verdict`, prep, the
  tokenizer, the decoding, the layer, the forward pass and generation.
- **CI** (`.github/workflows/ci.yml`, modeled on bend-ml's) runs `make setup prep check` on SmolLM2-135M on every
  push to `main` or `devel`, on pull requests and weekly. Only the toolchain and the Hugging Face download are
  cached. The weights, tables and the oracles' expected values are written again on every run, so a test never
  compares against stale references. The larger models stay out of CI (disk and time). The first run (push of
  `devel`, run 38071088670) passed in 8 min 28 s on GitHub's `ubuntu-24.04` runner, with empty caches.
- **The README** is rewritten for a first visit: what is proved, what is tested (a table over the three models),
  how to run it, and the limits, starting with "not benchmarked yet".


## 2026-10-11: first real benchmark, and the next step: an Array key/value cache

The evidence run of my measurement harness (private for now) measured
llama.bend at commit `a60877a` on an idle machine, against transformers 5.19, llama.cpp (F32) and candle (F32), all
producing the same tokens. Cost per generated token (loading and the prompt excluded), ms:

| | 135M, 1 / 16 threads | 360M, 1 / 16 threads | 1.7B over 128 tokens, 1 / 16 threads |
|---|---|---|---|
| llama.bend, tensor-array 0.1.6.0 | 143.6 / 108.3 | 336.1 / 220.8 | 2105 / 1587 |
| llama.bend, tensor-array 0.1.7.0 | 146.9 / 100.2 | 320.3 / 214.6 | 1927 / 1564 |
| transformers 5.19 (PyTorch 2.14.1) | 26.4 / 23.4 | 59.3 / 32.4 | 234 / 129 |
| llama.cpp, F32 | 23.7 / 13.6 | 63.0 / 28.3 | 321 / 101 |

- bend-ml-tensor-array 0.1.7.0 (four partial sums in the dot product) is worth moving to: -7.5% on the 135M and
  -2.8% on the 360M at 16 threads, -8.5% on the 1.7B at one thread, and no worse anywhere beyond the spread.
- **The cost of a token grows with the context.** Over 128 generated tokens, the 1.7B's own timestamps give 0.82 s
  per token in the first quarter and 2.54 s in the last at 16 threads (1.39 to 2.73 s at one thread): about 18 ms more
  for each position already in the cache. llama.cpp takes 101 ms per token for 32 tokens and for 128. Over 32 tokens
  llama.bend is 6x behind llama.cpp on 16 threads; over 128 it is 15x behind. At 0.82 s, the start of the curve is the
  weight products (the bands of bend-ml); everything above it is attention.
- **Why.** At every token and in every layer, `attention` (`llama/main.bend`) rebuilds the list of all cached rows
  (`rows`), transposes them into one column per key/value head (`cols`), scores the query against each key (`scores`,
  not tail-recursive) and builds the weighted sum one position at a time with a fresh list each time (`weighted`:
  `zip_with.add` of `scale.l`). Nothing in it runs in parallel. A cached position of the 1.7B holds 24 layers x 2 x 2048
  numbers, about 98,000; 18 ms per position is about 180 ns for each, against a few ns of arithmetic.

### Next step (milestone 9 candidate): the key/value cache in flat Arrays

1. **Cache.** Per layer, one `Array<F32>` for the keys and one for the values, capacity `maxT x kvw`, position t
   written in place at row t. The index stays in the type: a cache of t positions holds t rows, with a proved capacity
   bound (t < maxT, like `cap_ok` in tensor-array) instead of the `Snoc` chain. Restate `rows_len` and `causal` over it
   so the "a step cannot read a position not computed yet" guarantee survives.
2. **Attention kernels on the Arrays.** Scores of one query head against the t keys of its key/value head are a
   matrix · vector product with a stride (tensor-array's `gemm` already takes row and column strides); the weighted
   sum of the values is a transposed product. No list per position, no transposition per step.
3. **Parallel over key/value heads.** One parallel let over the head groups (32 for the 1.7B, 3 for the 135M), with the
   leaf as its own def (bend-ml NOTES, exp. 11 and 15) and one copy of the query per task, not of the cache.
4. **Measure** the per-position curve over 128 and 512 tokens on the three models, with the evidence harness, against
   llama.cpp. Pass criterion: a flat curve within the spread, as llama.cpp's, and the same tokens and logits within the
   current tolerance against transformers (the order of the sums in attention changes, so the logits will move in the
   last bits; `make bits` will show it).

Expected: the 1.7B back to about its 0.8 s floor at any length up to a few hundred tokens (about 3x over 128 tokens,
more over longer ones). After that, the floor itself is the weight products, which is bend-ml's work.

### Next steps, in order (2026-10-11)

1. **Move to `bend-ml-tensor-array@0.1.7.0`** (one import in `llama/main.bend`): -7.5% per token on the 135M and -2.8% on
   the 360M at 16 threads, -8.5% on the 1.7B at one thread, no worse anywhere beyond the spread. It changes the order of
   the dot products' additions, so `make bits` will report new bits: check `make check` against transformers first,
   then save the bits again (`bits.py save`). Same step: decide on the Bend pin (2.0.36 is bend-ml's now; 2.0.37 when
   it carries #1377).
2. **Milestone 9: the key/value cache in flat Arrays** (plan above). Pass criterion: a per-token cost that does not grow
   with the position, within the spread, over 128 and 512 tokens on the three models; the same tokens as transformers;
   `rows_len` and `causal` restated over the new cache.
3. Measure again with the measurement harness after each of the two, so the published numbers stay current.

## 2026-10-11: Bend 2.0.36

Moved from Bend 2.0.35 to 2.0.36, as bend-ml did in v1.2.2 (2.0.36 does not carry #1377 yet; the erased-last-parameter
pitfall still applies). `make laws` passes with both kernels, and `make bits` reports every forward and generation output
of the 135M identical to the bits saved on 2.0.35 (0 failures): the compiler change does not move a single F32 bit here.
Pins updated in `scripts/setup.sh` (version and both SHA256 sums), the CI step, the README badge and setup line, the
package README and CLAUDE.md.

## 2026-10-11: bend-ml-tensor-array 0.1.7.0

One import: the dot products now keep four partial sums (bend-ml exp. 17). On the 135M `make check` passes as before
(laws with both kernels, tokenizer, layer, forward and the twelve generations: same ids and text as transformers), and the
forward's worst logit error relative to the logits' magnitude drops from 2.1e-5 to 1.04e-5, the argmax the same at every
position: the new order of the additions is closer to transformers', as it was for bend-ml's GPT-2. The order changes the
bits, so I saved them again (`bits.py save`); `make bits` passes against the new ones. Timings from the evidence run of
the same day: -7.5% per token on the 135M and -2.8% on the 360M at 16 threads, -8.5% on the 1.7B at one thread.

## 2026-10-11: milestone 9, the key/value cache in flat Arrays

`KV<t>` replaces the `Snoc` chain: per layer, one `Array<F32>` of keys and one of values for each key/value head,
position p at `[p·head, p·head + head)`, written in place by `KV.push`. Attention no longer rebuilds or transposes
anything: the scores of a query head are one `gemm` of tensor-array (1 row, t + 1 columns, the keys' array read with
its row stride), and the weighted sum of the values another (t + 1 weights times t + 1 rows of `head`). The arrays are
handed back through records (`HO`, `AT`, `KA`), since an `Array` is not `Data`.

Laws: `causal` (attention at position t gives exactly t + 1 scores; the proof opens `gemm`'s one-constructor result
without computing the product and counts the numbers read back with `read_len`), `arrays_len` and `kv_heads` (an empty
cache holds one array of keys and one of values per key/value head). `rows_len` and `cols_len` went with the list
cache. Both kernels pass.

**Debt: the capacity is not proved.** `KV.empty(c, cap)` allocates `TA.cap_depth(cap·head)` slots, and an index past
the end wraps around, so a step beyond `cap` would overwrite position 0 silently. The demos pass the number of
positions they run (gen: prompt + n; forward: the ids; layer_test: n). The plan's bound (t < cap in the type, like
`cap_ok` in tensor-array) is left for later; until then the guarantee of `causal` is the number of rows read, not
that the later slots are absent from the value (they exist and hold zeros).

`make check` passes on the 135M: same ids and text as transformers on the twelve generations, forward logits worst
1.04e-5 (unchanged, at position 0), argmax the same everywhere, layer test 0 failures. The order of the sums in
attention changed, so 23 outputs had new bits; saved again (`bits.py save`), `make bits` passes.

First timing, old (`b212ccd`) against new on the same build setup, "Once upon a time" + 128 generated tokens, ms per
token from the program's own timestamps (one run each; the machine was not idle, so the old 135M is slower than in the
evidence run; the ratios and the slopes are the point, the absolute numbers wait for the harness):

| | first quarter | last quarter | mean | growth per position |
|---|---|---|---|---|
| 135M, 16 threads, old / new | 265 / 139 | 1129 / 187 | 687 / 170 | 9.0 / 0.5 ms |
| 135M, 1 thread | 213 / 155 | 790 / 200 | 477 / 186 | 6.0 / 0.5 ms |
| 1.7B, 16 threads | 1074 / 774 | 3842 / 897 | 2439 / 854 | 28.8 / 1.3 ms |
| 1.7B, 1 thread | 1781 / 1181 | 3200 / 1255 | 2620 / 1237 | 14.8 / 0.8 ms |

Same ids old and new in all four. The 1.7B over 128 tokens goes from 2.4 s to 0.85 s per token at 16 threads (2.9x),
back near the 0.8 s floor the plan expected. The curve is not perfectly flat: about 1 ms more per position on the 1.7B
(attention still reads t + 1 rows, and its heads run one after another; the plan's step 3, a parallel let over the
key/value heads, is not done). Still open for the pass criterion: 512 tokens, the 360M, and the evidence harness on an
idle machine against llama.cpp (next step).

## 2026-10-12: the key/value heads in parallel (milestone 9, step 3)

`attention` ran its key/value heads one after another (`attend`, a fold over the groups). It is now a tree of parallel
lets over the groups (`par_att`): the list of groups (`GW`: a group's query heads with its keys and values) is cut in
halves down to one group per leaf, each leaf runs `seq_att` (the old fold) and `at_join` puts the outputs and the cache
arrays back in group order. The depth comes from the number of key/value heads (`halvings`: 1 for the 135M's 3 heads,
2 for the 360M's 5, 4 for the 1.7B's 32). The emitted C has the two joins (`PAR_ATT_J91`, `PAR_ATT_J94`); the depth is
reused with `1n++e`; the last parameter is a runtime one and the list cut is a tail loop (the two pitfalls of CLAUDE.md).

- **Same bits.** Each head computes what it computed before, in the same order of additions: `make bits` reports all 23
  outputs of the 135M identical to the bits saved for milestone 9 (0 failures). `make laws` passes with both kernels.
- **360M against transformers:** the twelve generations give the same ids and text, chosen logits within 7.9e-7
  (0 failures).
- **1.7B against transformers:** the twelve generations give the same ids and text, chosen logits within 1.1e-6
  (0 failures; run alone after a first attempt next to other work was cut by a time limit). The 1.7B is where the
  tree is deepest (32 groups, depth 4).
- **Measured** in the evidence run of 2026-10-12 (the tables are in `BENCHMARK.md`), after a first attempt on
  battery was stopped (the harness now refuses to measure off mains power or outside the `performance` profile).

## 2026-10-12: milestone 9 closed (the evidence run)

Three builds on Bend 2.0.36 with tensor-array 0.1.7.0, on mains power in the `performance` profile, idle: `b212ccd` (list
cache), `aa60b5f` (Array cache, key/value heads in sequence), `bd912a7` (Array cache, heads in parallel), against
transformers, llama.cpp and candle; the 1.7B over 128 tokens (2 rounds), the three models over 32 (5 rounds) and, new,
over 512 tokens against llama.cpp (2 rounds).

**Pass criterion met.** The per-token cost no longer grows with the position: from the program's own timestamps, the
least-squares slope over 512 tokens is 0.18 / 0.00 ms per position on the 1.7B (1 / 16 threads), 0.08 / 0.04 on the 360M
and 0.05 / 0.04 on the 135M, against 15 / 20 ms per position with the list cache over 128 tokens. Over 512 tokens the
1.7B's first quarter costs 452 ms per token at 16 threads and the last 453. The tokens are the same as transformers' in
every block (32 tokens on all three models, 128 on the 1.7B), and a transformers run of 513 tokens on the 360M gives
llama.bend's ids exactly; llama.cpp leaves both after about 340 tokens on that prompt (its own F32 order of additions).

Cost per generated token, ms (medians):

| | list cache | Arrays, heads in sequence | Arrays, heads in parallel | llama.cpp |
|---|---|---|---|---|
| 1.7B, 128 tokens, 1 thread | 1985 | 1230 | 1288 | 319 |
| 1.7B, 128 tokens, 16 threads | 1692 | 427 | 385 | 98 |
| 360M, 32 tokens, 1 / 16 threads | 334 / 212 | 286 / 145 | 308 / 136 | 64 / 28 |
| 135M, 32 tokens, 1 / 16 threads | 141 / 100 | 122 / 67 | 121 / 74 | 24 / 14 |

- The Array cache makes the 1.7B 4.0x faster over 128 tokens at 16 threads (1.6x at one thread), and the gap to
  llama.cpp goes from 17x to 4.4x (3.9x with the heads in parallel).
- **The heads in parallel are a mixed result.** They help where there are many key/value heads and many threads (1.7B,
  32 heads, 16 threads: -10%, ranges not overlapping) and cost where there is nothing to split: +5% on the 1.7B and +7%
  on the 360M at one thread, where the fork tree is pure overhead; on the 135M (3 heads) and 360M (5) at 16 threads the
  difference is within the spread. I keep them; a next step is to choose the depth from the thread count, as the weight
  bands do (`depth_for`), so one thread runs the plain fold. That changes the timings, so it waits for the next run.
- At 16 threads the 1.7B's level varies between runs (367-516 ms per token, package at 75-90 °C) while each run's curve is
  flat; numbers at 16 threads carry that spread.
- What is left is the weight products (bend-ml's matrix · vector bands): 1.2 s per token on the 1.7B at one thread
  against llama.cpp's 0.32 s.

Still open from milestone 9: the capacity bound in the type (the debt above); a step past `cap` still wraps around.

## 2026-10-12: attention's order from the thread count

The parallel heads cost 5-7% on one thread (the fork tree is pure overhead there) and gain 10% on the 1.7B at 16
threads. `attention` now takes the model's parallel depth `d`, the one the weight bands already use (`depth_for`: 0 with
two threads or fewer, 4 otherwise): with `d = 0` it runs the plain fold (`seq_att`), otherwise the tree (`par_att`).
`d` lives in `Model` (`load_model` sets it), so `forward` keeps its signature; `block` takes it as a parameter, and
`demo/layer_test.bend` passes `depth_for` of its thread count.

- **Same bits on both paths:** `make bits` (all threads, the tree) and the same check with `--threads 1` (the fold)
  report all 23 outputs of the 135M identical (0 failures each). `make laws` passes with both kernels; the C still has
  `par_att`'s two joins.
- **Not measured yet.** The expected result is the faster of the two at each thread count (1.7B: about 1230 ms per token
  on one thread, 385 on 16, from the run of 2026-10-12), but that needs an idle machine on mains power. The measurement
  harness builds this commit as a fourth variant for the next run.

## 2026-10-12: going public waits for Bend 2.0.37

Decision: llama.bend stays private until it moves to the Bend release that carries #1377 (expected 2.0.37), so the
first public version is built on it, without the erased-last-parameter workaround. Milestones 9 and 10 of the plan
(package, benchmark, public repository) wait for that bump; the timing of attention's order by thread count waits for an
idle run.

## 2026-10-12: a fork-tree fix upstream, to measure with Bend 2.0.37

bendlang/bend#1475 (opened by wakamex, author of bend-bench): on the CPU, a call before each fork keeps a fork tree on a
few threads (256 leaves got 3.5x from 16 threads instead of 14x). `par_att` has that shape: each node calls `cut` on its
halves before it forks. The fix, bendlang/bend#1479 ("deal a slow grow's forks to idle threads"), was merged on
2026-10-12, after 2.0.36, so it should ship with #1377 in the next release (#1526, running such a task in place, is
still open). The parallel heads gained 10% on the 1.7B at 16 threads; measure them again after the bump.

## 2026-10-12: the cache's capacity, proved (`kv_room`)

The debt of milestone 9 ("the capacity is not proved") is paid in its arithmetic form. `KV.empty(c, cap)` allocates
`2^cap_depth(cap·head)` slots per array, and `KV.push` at position `t` writes `head` numbers from `t·head`. The law
`kv_room` says that for `t < cap`, `(1 + t)·head <= 2^cap_depth(cap·head)`: every number of a position below the
capacity falls inside the slots, so such a push never wraps around onto position 0. The proof is two new lemmas,
`leb_trans` and `leb_mul` (`a <= b` gives `a·h <= b·h`), and tensor-array's `cap_ok`. Both kernels pass; no run-time code
changed (`make bits`: every output identical).

What stays open: `cap` is not in `KV`'s type, so nothing stops a caller from pushing at `t >= cap`. Putting it there
(`KV<cap, t>`, with `KV.push` asking for `t < cap`) changes the signatures of `block`, `forward` and the demos' loops,
which would then have to prove `t < cap` at each step; left for the package's API review before publishing.

## 2026-10-12: the capacity in the cache's type (branch `api/kv-cap`, merged the same night)

A trial of the API change `kv_room` left open, on its own branch so the decision stayed Renan's; he chose to merge
it before the first publication. `KV<cap, t>` carries
the capacity; `KV.push`, `block`, `forward` (and `run`, `layers`, `forward.go`) take an erased proof
`room: {True{} == TA.leb(1n+t, cap)}`, so writing at `cap` or beyond does not compile. `step_room` and `step_inv` give
the proof to a loop that keeps `t + steps left = cap`; the three demos do (fuel in `gen.bend`, the list of ids or rows
in `forward.bend` and `layer_test.bend`), and the match on the counter refines the equation by itself.

- **Same program.** The C that Bend emits for `demo/gen.bend` and `demo/forward.bend` is byte for byte the C of
  `devel`: the indexes and the proofs are erased. `demo/layer_test.bend` differs only because its capacity is now the
  length of its rows (the same number, computed once).
- **Checks.** Both kernels; `make check` (0 failures); `make bits` with all threads and with `--threads 1`, every
  output identical; the twelve generations of the 360M and the 1.7B against transformers, 0 failures.
- **Cost for callers.** The signatures of `block` and `forward` grow by `cap` and `room`; a caller that walks the
  positions threads one erased equation. The README example compiles.

## 2026-10-13: Bend 2.0.37

Bend 2.0.37 came out on 2026-10-13 with the two changes the first public version waited for: bendlang/bend#1377 (my
PR: an erased last parameter no longer turns a parallel let into a sequential call) and #1479 (a slow grow's forks
go to idle threads, the shape of `par_att`). #1526 is not in it. Nothing in the release notes touches this code: the
breaking changes are a `Nat` crossing to a JS host and `F32.show` passed as a function (`demo/gen.bend` calls it), and
`--verdict` still uses Lean 4.34.0.

- **Pin.** `scripts/bump_bend.sh 2.0.37`: version and both SHA256 sums in `scripts/setup.sh`, the CI step, the README
  badge and setup line, the package README and CLAUDE.md. The Python venv had to be rebuilt (it still pointed at the
  repository's old path).
- **Laws.** `make laws`: both kernels, `ALL PROOFS CHECK`.
- **Numbers.** `make check` on the 135M, 0 failures; `make bits` with all threads and with `--threads 1`, every output
  identical to the bits saved on 2.0.36: neither fix changes the order of a sum. The twelve generations of the 360M
  and the 1.7B against transformers, 0 failures (the 1.7B's chosen logits within 1.1e-6).
- **The C.** `demo/gen.bend` still compiles `par_att` to its two joins (now named `PAR_ATT_J78` and `PAR_ATT_J81`).
  The binaries are less than half the size they were (`gen`: 1.09 MB on 2.0.36, 0.57 MB on 2.0.37).
- **No workaround to retire.** No def here relied on a runtime parameter after an erased one; the pitfall in CLAUDE.md
  is history now, and the advice to read the joins in the C stays.
- **Rejected programs.** `tests/bad_weight.bend` (the query and key projections of the 135M swapped) and
  `tests/bad_cap.bend` (a third write into a cache made for two positions) must not compile; `make laws` checks that
  the checker rejects both.

The effect of the release on speed is measured on its own: the same commit built with 2.0.36 and with 2.0.37, in one
session (`BENCHMARK.md`).

## 2026-10-13: the benchmark on Bend 2.0.37, against 2.0.36

The same commit (`3ea435a`) built with both releases, next to transformers, llama.cpp and candle, in one session on an
idle machine (16:26 to 19:35; `BENCHMARK.md`). Every system produced the same tokens.

- **No change in speed from 2.0.37.** Every difference between the two builds is within the spread of the samples, and
  the per-token timestamps agree (1.7B at 16 threads: 423 ms on 2.0.36, 426 on 2.0.37). The 10% that the parallel heads
  gained on the 1.7B at 16 threads (2026-10-12) did not grow with #1479. bend-ml's GPT-2 shows the same (its NOTES).
- **The 1.7B's black-box totals carry its loading.** The marginal cost is t(129) - t(1), and both runs load the model
  (66-73 s, varying by several seconds): on 2.0.37 at 16 threads the samples go from 432 to 510 ms per token, while its
  own clock says 426. The 512-token runs (423 ms at 16 threads, 1165 on one) are less exposed. A better protocol for a
  model that loads this slowly is a longer run or the program's own clock; I kept the black-box numbers as measured and
  say so next to them.
- **One thread runs the heads in sequence now** (`depth_for`, 2026-10-12): the 1.7B at one thread is 1161-1203 ms per
  token (1230-1288 for the two fixed orders on 2026-10-12), the 135M 111-121 (121-122).
- **Flat cost holds:** 0.04-0.18 ms of growth per cached position over 512 tokens.
- **Release media.** The README is rewritten around these results in bend-ml's identity (`docs/media/`, `make media`):
  every figure is drawn from `docs/media/numbers.json`, exported from the run's summary, or from real outputs
  (`scripts/capture_outputs.sh`). The launch video (`render_video.mjs`, attached to the v1.0.0 release, not committed)
  shows the 1.7B's own clock instead of the 2.0.36 bar, since it has no room for the note on loading.

## 2026-10-13: a stale comment in bend-ml-llama 0.1.0.0

The comment above `law kv_room` in `llama/main.bend` still says "The type does not stop a caller from pushing at
t >= cap; the callers size cap to the positions they run". That was true before `KV<cap, t>` (2026-10-12): now `KV.push`
asks for a proof that `t < cap`, so such a push does not compile. The comment shipped in `bend-ml-llama@0.1.0.0`, which
is permanent; it gets fixed with the next real change to the package (a comment alone is not worth a new version), as
with bend-ml's `bmv` comment.

## 2026-10-16: the weights straight into their arrays

`llama/load.bend` is `load_model` again, with each band of a weight matrix read by `read_f32` from
`bend-ml-binary-read@0.1.0.0` (bend-ml v1.3.0) into its array in one call, instead of 1 MB blocks that come back as a
list with one cell per byte. The norms' weights are short and still read as lists. `read_f32` is foreign code, so the
loader is its own file: `main.bend` keeps its plain-Bend loader and a clean `--verdict`, and `make laws` now fails if
it imports binary-read. The demos (`forward`, `gen`) use the new loader; `layer_test` reads its inputs as before.

Checks: `make bits` on the 135M identical (23 files), `make check` 0 failures; on the 360M and the 1.7B, which have no
saved bits, the old and the new `gen` give the same output in every run below.

Idle machine, Bend 2.0.37, medians; old and new alternated (load and ms per token from the program's own clock, 32,
16 and 8 tokens from "Once upon a time"; one thread pinned to CPU 3):

| model | load, 1 thread | load, 16 threads | ms per token, 1 thread | ms per token, 16 threads |
|---|---|---|---|---|
| 135M (5 rounds) | 6.10 → 0.67 s | 4.14 → 0.68 s | 121.2 → 121.1 | 70.3 → 70.9 |
| 360M (5 rounds) | 16.0 → 2.29 s | 11.1 → 1.90 s | 276.6 → 275.2 (*) | 121.6 → 118.3 |
| 1.7B (3 rounds) | 60.7 → 10.3 s | 69.4 → 8.1 s | 1131 → 1141 (*) | 338.1 → 327.3 |

(*) In the first series the new loader always ran second, and one thread looked 3% slower per token on the 360M and
the 1.7B. Re-run with the order alternated (6 rounds on the 360M, 4 on the 1.7B): 276.6 against 275.2 ms, and 1131
against 1141 ms with overlapping ranges (1119-1138 against 1131-1148), so no change beyond the spread; the loader does
not touch the products.

Start-up (load and one token, wall time, 16 threads, 3 alternated rounds) and peak memory: 135M 4.3 → 1.0 s, 767 →
718 MB; 360M 11.8 → 2.3 s, 2,314 → 2,270 MB; 1.7B 72.2 → 9.1 s, 6,828 → 6,787 MB. In `BENCHMARK.md`. The README's
start-up image (`06-startup.webp`) shows both bars, regenerated with `make media` from `docs/media/numbers.json`.

## 2026-10-16: generation without the activations it never reads

Found by Mathews Fernando (@MattCozendey) with his linter, [bend-lint](https://github.com/MattCozendey/bend-lint)
(rule `performance/unused_result`): `block` builds every layer's `Act` (eleven lists, among them copies of the rotated
heads) at every position, and generation never reads them; only the tests and a future backward pass do. He measured
19-25% per token by building `Act` empty.

`forward_gen` is `forward` for generation; `block_gen` is a copy of `block`'s body with `Act` left empty, and
`block_k` picks one of the two before anything is computed. A first version that chose inside `block`, after the
computation, kept every intermediate alive to the end and was 12-18% slower on one thread. `forward` and `block` are
unchanged (the package's API), and the tests still read the full activations.

Old (`demo/gen` on `forward`) against new, idle machine, the program's own clock, alternated (6 rounds for the 135M
and the 360M, 4 for the 1.7B), ms per token:

| model | 1 thread | 16 threads |
|---|---|---|
| 135M | 123.9 -> 124.1 | 73.0 -> 58.8 (-19%) |
| 360M | 296.5 -> 293.9 | 132.0 -> 106.6 (-19%) |
| 1.7B | 1166.0 -> 1166.6 | 359.5 -> 289.8 (-19%) |

The same tokens in every run; `make bits` identical, `make check` 0 failures. On one thread `forward_gen` keeps the
activations: without them (his version and `block_gen` alike) one thread measured 4% slower on the 135M and 11% slower
on the 360M (2% faster on the 1.7B), reproducibly and for no reason found yet, so with one band (`d = 0`, two threads
or fewer) generation runs as before.

Other findings of his linter here: `append_in_loop` and `deep_call_in_fork` in attention (he measured no change), the
tokenizer's `repeated_call` (no change), and one not yet tried: while it reads the prompt, `gen` computes the logits of
every prompt token and drops them (the embedding product, about a fifth of a position's work).
- The demos now import `bend-ml-bpe-tokenizer@0.1.3.0` (the erased `done`): tokenizing 19 KB 24.9 -> 12.2 s, the same
  ids; `make check` 0 failures, `make bits` identical.

## 2026-10-16: v1.1.0

The binary-read loader, `forward_gen` and `bend-ml-bpe-tokenizer@0.1.3.0`, released through pull request #6 (CI green).

## 2026-10-16: the prompt without its logits

The last untried finding of bend-lint's run (`unused_result` on `gen`'s prompt loop): while it reads the prompt, `gen`
computed every prompt token's logits, the final norm and the product by the embedding (49,152 x 576 on the 135M), and
dropped them. `forward_pre` gives the layers and caches without them; `gen` uses it for every prompt token but the last.
A 77-token prompt and 4 generated tokens, time to the first generated token (the program's own clock), alternated (4
rounds, 3 for the 1.7B): 135M 9.47 -> 7.93 s on one thread, 4.57 -> 3.83 on 16 (-16%); 360M 22.78 -> 20.23 and 8.21 ->
7.37 (-10 to -11%); 1.7B 90.44 -> 84.17 and 22.78 -> 21.55 (-5 to -7%). The same output in every run; `make bits`
identical, `make check` 0 failures. Generation after the prompt is unchanged (the same `forward_gen`).

## 2026-10-16: why one thread is slower without `Act` (not found yet)

The 360M on one thread, with `Act` (as `forward_gen` runs it there) against `block_gen` without it, 24 tokens, two runs
each, rusage of the whole process: user time 9.40-9.46 s against 10.12-10.20 s (+8%), system time 0.40 against 0.39-0.40
s, minor page faults 1,760 against 1,759-1,763, peak memory 2,939 MB both, no major faults. The difference is all in user
time: not allocation from the kernel, not memory pressure, but the computation itself, with more instructions or more
cache misses; one hypothesis is that without `Act` the intermediate lists are freed in the middle of the layer instead of
after it. Telling those apart needs hardware counters (`perf`, not installed here). Until then `forward_gen` keeps `Act`
on one band, where it measured faster.

## tensor-array 0.1.7.0 → 0.1.12.0: the load 1.7-2.4x faster (2026-10-16)

A profile of generation with one thread (bend2-ml's fork measurements of 2026-10-16) showed `cap_pair` at 39% of the
cycles of a short run: 0.1.7.0's `cap_depth` walks n steps to find an `Array`'s depth, and the loader asks it for every
band. tensor-array 0.1.10.0 replaced it by doubling (`cap_dbl`); nothing else that llama.bend uses changed up to 0.1.12.0
(0.1.11.0 chose the split depth from the work, 0.1.12.0 runs one-row products sequentially; generation runs `Bands` and
neither path).

Load ("weights loaded in"), 3 runs each, one thread on CPU 3 and 16 threads, 0.1.7.0 → 0.1.12.0:

| model | one thread | 16 threads |
|---|---|---|
| SmolLM2-135M | 0.71 → 0.40 s | 0.68 → 0.46 s |
| SmolLM2-360M | 2.44-2.56 → 1.25-1.31 s | 1.92-1.99 → 1.33-1.40 s |
| SmolLM2-1.7B | 10.9-11.0 → 4.52-4.57 s | 8.07-8.31 → 4.52-4.63 s |

Per token, unchanged (360M, 20 tokens, 3 rounds on 0.1.11.0: 269-271 against 273-278 ms on one thread, 98-105 on 16).
`make laws` (`--verdict` ALL PROOFS CHECK, both bad files rejected), `make check` 0 failures (the tokenizer, one layer,
the forward and 12 prompts of generation against `transformers`), `make bits` 0 failures at 135M.

## The one-thread regression without `Act`: code placement, not work (2026-10-16)

With `perf` installed, SmolLM2-360M on one thread (CPU 3), 5 rounds: without `Act` 313.0 ms per token against 284.8,
with 1.2% fewer instructions, cache and TLB misses within 3% (mostly fewer), and 6.6% more cycles. The hot loop (the dot
product, 75-82% of the cycles) is the same 322 instructions in both binaries, 16 bytes apart. Rebuilt from the same C
with `-falign-loops=64`, the gap falls from 4-6% to 2.1%, inside the rounds' spread. So the regression is where clang
places the hot loop, not something the program does; the hypothesis above (lists freed mid-layer) is out. `forward_gen`
keeps `Act` on one band, which costs nothing and happens to land the loop well with today's compiler. I reported the
underlying effect upstream as bendlang/bend#1648.

## 2026-10-17: bend-ml-llama 0.1.1.0

The package on BendHub was still 0.1.0.0 (2026-10-13): v1.1.0 released `forward_gen` on GitHub without publishing it.
Published `bend-ml-llama@0.1.1.0`, hash `0x8ff6f11df9bf3e5a1f5eaa324b7fef8f`, with `forward_gen`, `forward_pre` and
`bend-ml-tensor-array@0.1.12.0` (`make laws` with `--verdict` first). From a clean folder, `demo/gen.bend` and
`llama/load.bend` importing the published package generate the same 12 tokens as the local copy (135M, 16 threads). The
READMEs import 0.1.1.0.

## 2026-10-17: v1.2.0

tensor-array 0.1.12.0 (loading 1.7-2.4x faster), `forward_pre` and `bend-ml-llama@0.1.1.0` on BendHub, released through
pull request #8 (CI green).

## 2026-10-17: bend-lint on every change since its last pass

bend-lint is a dev dependency now (`package.json`, `bend-lint.json` with the 12 performance rules, `make lint`), run
before each release, a finding measured before it is taken. Its last pass was on `54e4a06` (2026-10-13). On the 5 Bend
files changed since, 11 findings, none taken: `unused_result` on `lg`, `nf` and `acts` in `gen`'s loop (`forward_pre`
returns them empty; `nf` is one 576-number list per token), `eager_branch` on `ids_ok` and `repeated_call` on `lcl` in
the tokenizer, `append_in_loop` on `group_att`/`seq_att` and `deep_call_in_fork` on `seq_att` (the four he applied and
measured as no change on 2026-10-16).

## 2026-10-17: bend-lint's attention findings measured at a long context

`append_in_loop` in `group_att`/`seq_att` with the fix (outputs reversed onto an accumulator, one reverse at the end),
SmolLM2-135M, a 1,190-token prompt, 8 tokens, 16 threads, 3 rounds alternated: first token 79.7-79.9 s against 79.8-80.6
s, 93-99 ms per token in both, the same tokens. The appends run over a layer's query heads, not over the context. Not
taken; the findings carry a `bend-lint: disable-next` directive with the reason, so `make lint` is clean (0 findings, 4
suppressed).

## 2026-10-18: generation with the products on the GPU (preliminary)

bend-ml-tensor-gpu 0.1.0.0 (bend-ml, not on BendHub yet; a byte-exact copy in `vendor/`) runs tensor-array's products as
one `!` call (a bang) each, on the GPU, with tensor-array's bits. `llama/gpu.bend` is the forward pass for generation
(`forward_gen`, `forward_pre`, `block_gen`'s layer) with every matrix · vector product through `TG.matmul_nt(1n, ...)`;
`demo/gen_gpu.bend` is `demo/gen.bend` on it, and `make bench-gpu` (or `GPU=1 scripts/bench.sh`, `GPU=off` for `--gpu
off`) checks its tokens. Like `load.bend`, it stays out of `main.bend`: `make laws` now also checks that `main.bend`,
`load.bend` and `tests/` do not import tensor-gpu.

Correctness. SmolLM2-135M and 360M: the 128 tokens of `make bench` equal transformers' on the GPU build and with
`--gpu off` (`bench/expected-smollm2-360m.txt` is new, from `reference/bench_ref.py`). The 12 prompts of `gen.json`
give the same output as `demo/gen`, logit bits included: at 135M against `make bits`'s saved files (0 failures, GPU and
`--gpu off`), at 360M against `demo/gen` run beside it (no saved bits for the 360M).

Two things I found on the way:

- With the host's attention in parallel (d = 4 on 16 threads) only 48 of a run's 4,007 products reached the device
  (nsys): a bang that follows parallel lets in the same evaluation runs on the CPU threads (Bend's SHADERS guide). The
  GPU path runs attention's heads one after another (d = 0), and then all of them do.
- A bang costs about 1 ms whatever its size (median 1.05 ms for the 576 x 960 product, nsys), so the products that read
  the same vector are stacked into one: q, k and v in one matrix of dim + 2·kvw rows, gate and up in one of 2·ffn rows,
  copied at load time. Four bangs a layer instead of seven (121 a token on the 135M instead of 211). Each row is still
  its own dot product, so the bits do not change.

Speed, preliminary (other work was running, load average 2-5): RTX 4050 Laptop (6 GB, driver 615.78.08), NVRTC 12.9, Bend 2.0.37, 128
tokens from "Once upon a time", ms per token by the program's own clock, 3 alternated rounds, all within 2%:

| model | CPU path, 16 threads | GPU path | GPU path, 7 bangs a layer | GPU path `--gpu off` |
|---|---|---|---|---|
| 135M | 61.1-62.8 | 193.2-193.6 | 310.9-311.9 | 71.9-72.1 |
| 360M | 109.4-110.9 | 263.8-264.8 | 377.2-379.5 | 156.5-158.8 |

The GPU path is 3.1x slower on the 135M and 2.4x on the 360M. Where a 135M token goes (nsys, 16 tokens): about 130 ms
in its 121 bangs (1.05 ms each; the 49,152-row logits product about 4 ms) and about 80 ms on the host between them, of
which the layer's own work is some 25-30 ms (the products are 75-82% of a one-thread token) and the rest is managed
memory: 11,700 host page faults and 6,400 device page faults a token, about 12 MB moved to the device and 9 MB back. The input vector is
written on the host and read by the device, the result the other way, and the host's allocator reuses blocks the device
touched. The weights stay on the device after the first token. Each product also runs 1 row of a 4 x 4 tile and leaves
most lanes idle (144 leaves for a 576-row product). The fixed cost is the package's; batching rows (the prompt's
positions as one product) is what would amortize it, and generation has one row a token.

SmolLM2-1.7B (6.8 GB of F32 weights, more than the card's 6 GB): with the default span the program stops ("out of
memory: run again with a bigger span, as in --gpu 8GB"); with `--gpu 12GB` it runs oversubscribed, 4 tokens with the CPU
path's ids and logit bits, 1.58 s a token (the CPU path: 0.25 s), 7.5 GB peak host memory. Tried once, not pursued.

bend-ml-tensor-gpu 0.1.0.0 is on BendHub (2026-10-18): `llama/gpu.bend` imports it from there and `vendor/` is gone.

## bend-ml-tensor-array 0.1.14.0 and bend-ml-tensor-gpu 0.1.2.1 (2026-10-18)

- The imports moved from tensor-array 0.1.12.0 and tensor-gpu 0.1.0.0 to the current versions (0.1.13.0's `cap_depth`
  compares natively; 0.1.14.0 adds an opt-in precise product that llama.bend does not use; tensor-gpu 0.1.1.x adds bangs
  over any leaf code and 0.1.2.x the precise product). `make check` and `make bits` pass with the same bits; generation
  with the products on the GPU (`GPU=1 scripts/bench.sh`, busy machine): 195.7 ms a token, the tokens transformers'. The
  published `bend-ml-llama` keeps the old pins until its next release.

## The GPU path on an idle machine (2026-10-18)

The preliminary GPU numbers above, measured again in BendTorch's final idle round (commit 0059746, bend-ml-tensor-gpu
0.1.2.1, driver 615.78.08): 128 tokens from "Once upon a time", ms per token by the program's clock, medians of 5
alternated rounds, the tokens checked against `transformers` in every run.

| model | CPU path, 16 threads | GPU path |
|---|---|---|
| 135M | 61.5 (61.1-62.2) | 193.0 (192.6-193.3) |
| 360M | 110.2 (109.6-111.6) | 263.7 (262.4-264.6) |

The same as on the busy machine, within 1%: the GPU path is 3.1x slower on the 135M and 2.4x on the 360M. The README
now gives these numbers; the 1.7B's oversubscribed 1.6 s a token stays a single busy-machine run.

## Off bend-ml-tensor (2026-10-19)

- bend-ml-tensor is frozen (bend-ml NOTES, 2026-10-19), so llama.bend no longer imports it. Its five list helpers
  (`zip_with.add`, `zip_with.mul`, `scale.l`, `sum.go`, `softmax.l`, with softmax's own helpers) are now `list.add`,
  `list.mul`, `list.scale`, `list.sum.go` and `list.softmax` in `llama/main.bend`, copied with the same bodies (checked
  mechanically against the package's source: only the names differ), so every operation runs in the same order.
  `llama/gpu.bend` uses them through `M.`.
- Same bits: `make laws`, `make check` and `make bits` (135M, 23 files identical); built before and after, the forward
  pass and generation on the CPU, and generation on the GPU and with `--gpu off`, byte for byte identical at 135M and
  360M (tokens and logit bits, 11 forward and 12 generation prompts); the 1.7B on the CPU, 2 prompts of 12 tokens,
  identical. `make bench-gpu` (135M, 360M, GPU and `--gpu off`) and `make bench` give transformers' tokens. The device
  code is byte for byte the same.
- The saved bits now exist for all three models (2026-10-19): `bits.py save` for 360M and 1.7B (23 files each, in the
  local `data/<model>/test/bits/`, the 1.7B under the heavy-run lock), then `bits.py check` identical, so `make bits
  MODEL=smollm2-360m` and `MODEL=smollm2-1.7b` work like the 135M's.

## bend-ml-llama 0.2.0.0 (2026-10-21)

- Published `bend-ml-llama@0.2.0.0`, hash `0x7ac61588953ec1faa925002b4f879bcf`, from `llama/main.bend` (it imports
  `bend-ml-tensor-array@0.1.14.0` only; `gpu.bend` and `load.bend` stay in the repository). The minor version moves
  because the package no longer imports bend-ml-tensor and its list helpers are its own (`list.*`, above).
- From a clean folder, `demo/gen.bend` and `llama/load.bend` importing the published package pass `reference/test_gen.py`
  (135M, every prompt: the same ids and text as transformers). The READMEs import 0.2.0.0.

## Bend 2.0.38 (2026-10-23)

- `scripts/bump_bend.sh 2.0.38` moved the pin (the sums match the ones I computed for bend-ml). Its README patterns no
  longer matched the badge and setup line as the README writes them now; they do again, and it rewrites CONTRIBUTING's
  setup line too.
- **Runtime options between `+RTS` and `-RTS`** (bendlang/bend#1530, breaking): `scripts/bench.sh` wraps `--threads` and
  `--gpu` in the bracket when the `bend` that built the program is 2.0.38 or later, and passes them bare before, so
  `bench_compare.sh` still compares an older Bend with a newer one. Both versions give the expected 128 tokens.
- docs/release.md's steps with 2.0.38: `make laws` (`ALL PROOFS CHECK`, both bad programs rejected), `make check` on the
  135M (0 failures), `make bits` (every output identical) and the same with one thread (`BENDRTS="--threads 1" make
  bits`, the environment form of the new options), `reference/test_gen.py` on the 360M and the 1.7B (0 failures each),
  and the emitted C still has `par_att`'s two joins (now `..._par_att_j75` and `_j78`, lower case).
- No source changed, so `bend-ml-llama` is not republished.
- **Speed, the same commit (`108020e`) built with 2.0.37 and 2.0.38**, SmolLM2-135M, 5 alternated rounds in one session
  on mains power (my measurement harness, `smol135` block; medians and interquartile ranges, ms per token): one thread 115.4
  (114.5-118.0) on 2.0.37 against 113.4 (113.2-113.4) on 2.0.38; 16 threads 57.7 (57.3-58.1) against 58.6 (57.9-58.7).
  At most 2% either way, with the same tokens: no change worth a new `BENCHMARK.md`, which stays dated (Bend 2.0.37).

## Guards for the runtime options (2026-10-23)

- Since Bend 2.0.38 a runtime option written outside `+RTS ... -RTS` is not an error: the program gets it as an argument
  and runs on the default thread count, so a 1-and-16-thread check passes while testing nothing. After fixing about 60
  such calls by hand across the projects, I added three guards:
  1. `scripts/check_rts.py`, run by the checks (and CI): it fails on any tracked line with `--threads` or `--gpu` left
     once the `+RTS ... -RTS` spans are taken out, except the lines in `rts-allow.txt`, each with its reason (the log,
     other programs' own `--threads`). `--self-test` shows it finds a bare option and passes a bracketed one; a bare
     `--threads` planted in a Makefile fails the checks.
  2. Test programs that take no arguments refuse any, with exit 2 and a message that names `+RTS` (`IO.args()` holds the
     program's name only, on C and on JavaScript; the runtime takes `+RTS ... -RTS` out first). The checks run one with a
     bare `--threads 16` and require the refusal.
  3. `scripts/rts_probe.py`: a parallel program run with `+RTS --threads 1 -RTS` must use at most 1.5 cores, and with
     `--threads 16` several. Local only: CI sets `SKIP_RTS_PROBE=1`, and it skips itself under 8 cores. With a wrapper
     that drops the bracket (a runtime that ignores it), one thread used 10.1 cores and the probe failed, as it should.
  On this repository: no test program needed the refusal (every one it runs reads arguments and breaks on an extra one);
  the probe runs 24 tokens of the 135M's generation, 1.00 and 6.2-6.3 cores; `scripts/bench.sh` keeps the bare form for
  a Bend before 2.0.38, an exception with its reason.

## Bend 2.0.39 (2026-10-24)

- **Pin.** `scripts/setup.sh` (version and both SHA256 sums), the CI step, the README badge, setup line and "runs on",
  CONTRIBUTING, `llama/README.md` and CLAUDE.md. Nothing in the code changed.
- **`bend --publish` sends only files inside the entry's directory** (#1836): `llama/` has plain files only and imports
  nothing by `../`, so `bend-ml-llama` publishes as before.
- docs/release.md's steps with 2.0.39: `make laws` (`ALL PROOFS CHECK`, both bad programs rejected), `make check` on the
  135M (0 failures; the probe: 1.00 and 6.97 cores), `make bits` (every output identical) and the same with one thread
  (`BENDRTS="--threads 1" make bits`), `reference/test_gen.py` on the 360M and the 1.7B (0 failures each), and the
  emitted C still has `par_att`'s two joins (`..._par_att_j75` and `_j78`).
- No source changed, so `bend-ml-llama` is not republished.
- **`make bench` across the last three releases** (`scripts/bench_compare.sh`, idle machine on mains power, `performance`
  profile, 5 alternated rounds each, the same commit `e0de45a`; `bench/history.md`): 2.0.37 against 2.0.38, 121.5 / 62.1
  against 120.2 / 64.2 ms per token (1 / 16 threads); 2.0.38 against 2.0.39, 119.7 / 64.1 against 116.4 / 60.5. The
  rounds do not overlap: 2.0.39 is about 3% faster on one thread and 6% on 16, and 2.0.38 was about 3% slower than
  2.0.37 on 16 threads (the run of 2026-10-23 saw at most 2% either way, on a busier machine). Same tokens in every run.
  `BENCHMARK.md` stays dated.


## Idle round on Bend 2.0.39 (2026-10-24)

- **2.0.38 against 2.0.39, the same commit (aae14b4)**, the cross-system harness, idle machine, 5 alternated rounds:
  the 135M takes 51.6 ms a token on 16 threads with 2.0.39 against 58.7 with 2.0.38 (ranges 51.0-54.4 and 58.3-58.9),
  and 114.1 against 116.3 on one thread (110.4-116.1 and 115.1-118.5: they overlap). The same output with both.
- **Hardware counters** (`perf stat`, 33 tokens, 3 alternated rounds, one thread): 2.0.39 runs 2.5% fewer instructions
  (68.96 G against 70.73 G), 4.2% fewer cycles and about as many cache misses; on bend-ml's GPT-2 1.4% fewer
  instructions and 7% fewer cycles. Most of the gain is more instructions per cycle, not less work.
- **GPU** (the overnight kit, 128 tokens, 5 rounds): the 135M 178.9 ms a token (193.0 on 2026-10-18) against 60.5 on
  16 CPU threads, the 360M 230.6 (263.7) against 107.3. Bend and the code both changed since 2026-10-18.
- The README carries the 16-thread result and the GPU line.

## The fast loaders read hf/model.safetensors (2026-10-25)

- `load.bend` (the demos' loader) and `gpu.bend` read every tensor from the downloaded `hf/model.safetensors` with
  `bend-ml-binary-read@0.2.0.0`'s `read_bf16_at`, each BF16 number widened exactly to F32, instead of `w/<name>.bin`'s
  F32 copies. `reference/prep.py` writes `w/st.txt`: each tensor's byte offset, as two U32s (hi, lo), in the order the
  loaders walk; `prep.py --check` verifies it, and `prep.py --index` writes it for a model prepared before.
  `main.bend`'s plain-Bend loader still reads the F32 files (`layer_test`, and `prep --check` compares them).
- The numbers are the same, so the outputs are: `make bits` identical on 135M and 360M (forward and generation),
  `make check` passes, the 1.7B continues "The capital of France is" with " Paris" as before, and the GPU path gives
  the CPU's 12 tokens on 360M.
- Speed and memory: loading the 1.7B took 4.55 s against 4.60 s, peak 6.9 GB either way (busy machine, 2 rounds, the
  files in the page cache). Half the bytes are read, but filling the arrays is the cost. What changes is that
  generation no longer needs the 6.4 GB of F32 copies for the 1.7B; `make prep` still writes them for main.bend.
- `make prep F32=0` skips the F32 copies, for generation only (1.7B: 6.4 GB less on disk): `prep --check` then skips
  their comparison, and a missing copy otherwise fails the check (it used to stop with a traceback). Tested on 135M with
  `w/*.bin` moved away: `prep --check` with F32=0 passes, `gen` gives the same text, and without F32=0 the check fails.

## The release check's "COMPILED: tests/bad_weight.bend" was the harness (2026-10-27)

- Issues #9 (2.0.38) and #13 (2.0.39) both said "programs that must not compile: COMPILED: tests/bad_weight.bend".
  Neither program compiles: 2.0.37, 2.0.38 and 2.0.39 all reject both, with the same error (bad_weight: `Bands<576n,
  576n>` expected, `Bands<192n, 576n>` observed, in `swap`; bad_cap: `True{}` expected, `False{}` observed, in
  `third`), and bend exits with status 1 for each.
- The cause was the workflow's loop, `bend f 2>&1 | grep -q "^- expected" || rejected="COMPILED: $f"`. GitHub runs
  `shell: bash` with `-eo pipefail`, so the pipe took bend's status, 1 for a rejected program, and the `||` fired for
  both files; the message named only the last one. `make laws` runs the same pipe under `sh`, without pipefail, so it
  passed (as NOTES said for 2.0.39). Reproduced here with `bash -eo pipefail -c` on the old loop.
- `scripts/check_rejected.sh` replaces both loops: it reads bend's status directly, requires `SOME PROOFS FAIL`, and
  checks the error against `# expected:`, `# observed:` and `# location:` lines in each bad program, so a program
  rejected for another reason (a failed import, a different mismatch) fails the check too. Tried with the swap
  undone (exit status 0), with gate and down swapped (a different expected shape) and with the marker removed: each
  fails, and the two real programs pass on 2.0.37, 2.0.38 and 2.0.39, under `sh` and under `bash -eo pipefail`.

## bend-lint 0.1.1 (2026-10-28)

- `package.json` asks for bend-lint ^0.1.1 and `bend-lint.json` for `bend-lint-rules@0.1.1.0`, which adds
  `performance/template_value_field` (a value field of a record of functions that reads a template, rebuilt at every
  use; found in BendTorch). It is on at upstream's severity, `information`. `make lint`: the same 9 findings and 4
  suppressed as with 0.1.0 (file, line and rule), none from the new rule, so nothing new to measure.
- One earlier `make lint` with 0.1.0 on the same tree stopped with "the checker failed: checking demo/gen.bend: Maximum
  call stack size exceeded" on a busy machine; run again, it passed. Not seen with 0.1.1.

## The merges table parsed once in generation (2026-10-28)

- `demo/gen.bend` and `demo/gen_gpu.bend` parsed `merges_num.txt` (443 KB of digits for SmolLM2) three times: once in
  `run2` for the malformed-table check, and twice in `generate`, which built the rules once for encoding the prompt and
  again for decoding the text. Now `run2` parses it once and `generate` builds the rules once and reuses them (`+`).
- Instructions (`perf stat -e cpu_core/instructions/u`, one thread pinned to a P-core, 135M, "The capital of France
  is", 1 token): 12,026 million before, 11,952 with the rules built once, 11,831 with the parse shared too, 1.6% fewer
  in all (195 million, before the first token). Each run repeated, within 0.01%. A generated token costs about 1,850
  million, so this is a start-up saving only.
- The same bits: `make check` passes and `make bits` is identical, on 16 threads and on one. `reference/test_gen.py`
  now also checks that `gen` refuses a malformed merges table (odd count, a forward reference) before reading anything
  else; the old binary passes it too.
- Checked at the same time: the greedy `argmax` (`llama/main.bend`) is one pass. `gt_head` compares only the head of
  the rest of the list with the best so far, so a list of N logits takes N-1 comparisons. Measured on a list of
  descending F32: 72.6, 73.0 and 73.0 instructions per element at 49,152, 98,304 and 196,608 elements (building the
  list included), linear; it is under 0.2% of a token.

## bend-lint 0.2.2 (2026-10-30)

- `package.json` asks for bend-lint ^0.2.2 and `bend-lint.json` for `bend-lint-rules@0.2.2.0`: with 0.1.x in
  `node_modules` the rules no longer built (a type mismatch on the rule API), so `make lint` stopped before any finding.
- With 0.2.2 it reports the same 9 findings as in the 2026-10-17 pass, none new. Each now carries a `disable-next`
  directive with its reason (`unused_result` on `forward_pre`/`forward_gen`'s empty or needed outputs and on
  `layer_test`'s `y`, `eager_branch` on `ids_ok`, `repeated_call` on `lcl`), so `make lint` is clean: 0 findings, 13
  suppressed.

## v1.4.2 gates (2026-11-01)

- What v1.4.2 carries over v1.4.1: the merges table parsed once in generation (2026-10-28), bend-lint 0.2.2 with the
  nine findings suppressed with their reasons (2026-10-30), and a docs pass: `docs/release.md` is now a checklist for
  every bump and release, without the v1.0 launch leftovers; `docs/plan.md` marks safetensors half done and the
  compile-time and larger-model risks settled; the README drops the 2.0.36-vs-2.0.37 frame. Nothing under `llama/`
  changed, so `bend-ml-llama@0.2.0.0` is not republished.
- docs/release.md's steps on Bend 2.0.39 (a busy machine; no timing taken): `make laws` (`ALL PROOFS CHECK`, both bad
  programs rejected with their own error), `make check` on the 135M (0 failures; the probe: 0.99 and 6.27 cores),
  `make bits` and `BENDRTS="--threads 1" make bits` (every output identical), `reference/test_gen.py` on the 360M and
  the 1.7B (12 prompts each, 0 failures), and the emitted C still has `par_att`'s two joins (now `..._par_att_j76` and
  `_j79`).

## The benchmark on Bend 2.0.39 (2026-11-01)

`BENCHMARK.md` measured again with the protocol of 2026-10-13, on what is published: `998a3e0` (the code under `llama/`
is v1.4.1's) built once with Bend 2.0.39, tensor-array 0.1.14.0, binary-read 0.2.0.0. The 2.0.36 build is gone from
the file; one llama.bend build, next to the same baselines at the same versions (transformers 5.19 with PyTorch 2.14.1,
llama.cpp `23b0202` with F32 GGUFs, candle `c68b249` F32), all installs still on disk.

- **Method.** My measurement harness (private for now), the same blocks as 2026-10-13: 32 tokens on the 135M and 360M
  (5 rounds), 128 on the 1.7B (3 rounds), 512 against llama.cpp (2 rounds); every round in a fresh shuffled order; the
  marginal cost t(n+1 tokens) - t(1 token); one thread pinned with `taskset -c 3`, 16 threads unpinned; peak memory from
  one more run per case. "Once upon a time", greedy. 06:21 to 08:17, on mains power in `performance`.
- **Load.** Before each block a preflight (mains, profile, load, CPU 3's sibling idle) and `uptime`, waiting until the
  one-minute load was under 1.0 with no other process above 10% CPU: load 0.52, 0.98, 0.60, 0.79, 0.62 and 0.85 at the
  start of the six blocks. Idle agent processes (two `codex`, one `codex-code-mode`, one `claude`, under 3% CPU) were
  running and flagged by the preflight; nothing else. The load at the end of each block (2.7 to 8.7) is the
  benchmark's own 16-thread runs.
- **Raw numbers**, ms per generated token, medians (min-max), llama.bend:

  | block | 1 thread | 16 threads |
  |---|---|---|
  | 135M, 32 tokens | 118.3 (117.6-122.9) | 52.9 (52.2-53.9) |
  | 360M, 32 tokens | 272.0 (268.9-279.7) | 98.3 (96.0-102.8) |
  | 1.7B, 128 tokens | 1233 (1209-1239) | 297.0 (296.9-298.1) |
  | 135M, 512 tokens | 128.0 (127.3-128.7) | 72.7 (72.5-72.9) |
  | 360M, 512 tokens | 301.9 (301.4-302.3) | 117.9 (117.7-118.1) |
  | 1.7B, 512 tokens | 1239 (1237-1242) | 294.1 (293.6-294.5) |

  Baselines (1 / 16 threads): transformers 27.1 / 21.0, 60.0 / 38.2, 238 / 125; llama.cpp 23.8 / 13.9, 63.3 / 28.2,
  326 / 101 (512 tokens: 25.4 / 14.3, 64.9 / 28.8, 332 / 104); candle 26.8 / 29.2, 71.5 / 77.3, 298 / 308.
  transformers on 16 threads spreads widely (135M 14.7-37.8 ms, 360M 20.2-60.3 ms). Every case gave the reference
  tokens, except llama.cpp on the 360M over 512 tokens, which leaves them after about 340 tokens at the same place as
  on 2026-10-12 and 10-13.
- **Against 2026-10-13** (2.0.37, tensor-array 0.1.7.0, the old loader, before `forward_gen`): 16 threads 17-31% faster
  per token on every model (1.7B over 128 tokens 492 to 297, 426 to 296 by its own clock); one thread within -4% to
  +6% (1.7B over 512 tokens 1165 to 1239, the largest). Under the 15% I treat as session-to-session spread, so not a
  regression, and the baselines moved 0-6% between the sessions.
- **Loading.** 0.5, 1.2 and 5.1 s to load and generate one token on 16 threads (2026-10-16: 1.0, 2.3 and 9.1 s; part
  of that is tensor-array 0.1.12.0's `cap_depth`). Peak memory 716, 2,255 and 6,819 MB; the 1.7B on one thread peaks
  at 6,800 MB (8.4 GB with the old loader).
- **Flat cost.** Growth per cached position over 512 tokens 0.04-0.21 ms, as before (0.04-0.18). For the 1.7B the
  harness keeps only the last 496 timestamps of the output.
- `bench/history.md`: `scripts/bench_compare.sh` with 2.0.38 and 2.0.39 at `998a3e0`, after the run (load 0.62 at the
  start): 122.3 / 60.2 ms on 2.0.39 against 123.7 / 63.9 on 2.0.38, the same direction as 2026-10-24.
- `docs/media/numbers.json` is exported from this run, and `make media` redrew the README frames; the deck lost the
  2.0.36-vs-2.0.37 slide, so the flat-cost and start-up frames are now `04-` and `05-`.
- Not measured: the unmerged BF16 plain-Bend loader (it changes `main.bend`'s loader, which only `layer_test` uses, so
  a load-time note needs its own program); the 1.7B on the GPU.

## bend-lint's eager_branch and repeated_call fixed (2026-11-01)

- `ids_ok` (`demo/tok.bend`, the merges-table check in `gen` and `gen_gpu`) computed `ids_ok` of the rest even after a
  bad rule had decided the result, so the walk always reached the end of the table. Now `ids_go` takes the check of the
  previous rule as a parameter and matches it before going on, the shape bend-lint suggests inside a loop (a helper
  that branched first would have to call the loop back, and Bend has no mutual recursion). The result is the same; on
  a malformed table the walk stops at the first bad rule, and it is now a tail loop.
- `ws3` called `lcl(run, 0n)` twice; it binds it once (`+l`).
- Both directives are gone: `make lint` gives 0 findings, 11 suppressed (13 before). The same bits: `make bits`
  identical on 16 threads and on one, `test_tok`/`test_detok` and `test_gen` on the 135M pass, with the malformed
  tables still refused.
- **Timing, before (devel at `44b3d20`) against after (this change, rebased on it)**, idle machine, 5 alternated
  shuffled rounds, one thread pinned with `taskset -c 3`, `perf stat` in user mode, medians (the one-minute load 0.52
  to 0.89 before each round; idle agent processes under 3% CPU). Three programs where `ids_ok` and `ws3` run: `tok` on
  "hello world" (start-up and the table check over the 49,152 merges; 20 runs a round), `tok` on 16 KB of
  `llama/main.bend` (whitespace runs for `ws3`), and `gen` on the 135M with one token (start-up to the first token; 3
  runs a round).

  | program | before | after | instructions/u before | after |
  |---|---|---|---|---|
  | `tok`, "hello world" | 36.3 ms | 36.1 ms | 343.8 M | 345.4 M |
  | `tok`, 16 KB of code | 13.88 s | 13.97 s | 247.646 G | 247.642 G |
  | `gen`, 135M, 1 token | 0.682 s | 0.682 s | 10.331 G | 10.329 G |

  No change: every gap is under 1% in time and 0.5% in instructions, with the ranges overlapping, and the outputs are
  identical. As expected from both findings: binding `lcl` once measured no change on 2026-10-16, and the table check
  runs once per run (all of `tok` on "hello world", the table check included, is 36 ms of the 0.68 s). The fixes make
  the code cleaner (a tail loop, no suppressions), not faster.

## The GPU path on an idle machine, the 1.7B included (2026-11-01)

- `demo/gen_gpu.bend` at `44b3d20` (bend-ml-tensor-gpu 0.1.2.1, Bend 2.0.39, driver 615.78.08), built once; the 1.7B
  with `+RTS --gpu 12GB -RTS` (it does not fit in the card's 6 GB), the 135M and 360M with the default span; the
  default thread count. 3 alternated rounds, each case in a fresh shuffled order; the cost per token as in
  `BENCHMARK.md`, t(129 tokens) - t(1 token) over 128, and the program's own clock next to it. "Once upon a time",
  greedy; every run gave the reference tokens (transformers' for the 135M and 360M, the CPU path's 129 for the 1.7B).
- **Load.** Before each round the preflight and `uptime`, waiting for a one-minute load under 1.0 with no other process
  above 10% CPU: 0.29, 0.70 and 0.50 at the start of the rounds (1.5 to 1.7 at their end, the runs' own). Idle agent
  processes (two `codex`, one `codex-code-mode`, one `claude`, under 3% CPU) were running and flagged by the preflight.
- **Numbers**, ms per generated token, medians (min-max):

  | model | many minus one | program's clock | peak host memory | 16 CPU threads (`BENCHMARK.md`) |
  |---|---|---|---|---|
  | 135M | 184.1 (183.5-186.5) | 184.1 (183.8-185.0) | 0.85 GB | 52.9 (32 tokens) |
  | 360M | 239.8 (224.5-240.8) | 239.3 (239.2-240.2) | 2.4 GB | 98.3 (32 tokens) |
  | 1.7B | 1565 (1557-1571) | 1556 (1556-1556) | 7.6 GB | 297 (128 tokens) |

  The 360M's low 224.5 is one one-token run that took 5.3 s instead of 3.1; its clock did not move. The 1.7B's
  oversubscribed 1.58 s a token of 2026-10-18 (one busy run, 4 tokens) holds: 1.56 s, 5.3x the CPU path on 16 threads;
  the 135M is 3.5x and the 360M 2.4x. Against 2026-10-24's overnight kit (178.9 and 230.6) the 135M and 360M are 3-4%
  slower, under the spread I accept between sessions. Loading the 1.7B and generating one token takes 12.5 s (6.4 s of
  it reading the weights).
- The README's GPU line now carries these numbers.

## The demos' loader walks the band depth (2026-11-01)

- `llama/load.bend`'s `load_tree` built a `TA.Bands.zeros` tree only to read its shape, a zeroed copy of every weight
  thrown away unread (bend-ml found the same in its GPT-2 demo). It now walks the depth directly. Measured on an idle
  machine, 7 shuffled rounds plus 3 rebuilt and swapped, the time to "weights loaded in": 135M 0.275 → 0.204 s, 360M
  1.036 → 0.778 s, 1.7B 3.84 → 3.04 s on one thread (-21% to -26%), -22% to -23% on 16. Ids and logit bits unchanged,
  `make bits` and `make check` pass. The package's own loader in `llama/main.bend` has the same tree; changing it means
  republishing `bend-ml-llama`, so it waits for the release after v1.4.2.

## v1.4.2 release (2026-11-01)

- The gates of the morning ran on the code before `543d04c` (the demos' loader), which `gen` and `forward` use, so the
  checklist ran again on `8a01091`, Bend 2.0.39, a busy machine (no timing taken): `make laws` (`ALL PROOFS CHECK` from
  bend and from `--verdict`, both bad programs rejected with their own error), `make check` and `make bits` on the 135M
  (0 failures, every output identical), `BENDRTS="--threads 1" make bits` (identical), `reference/test_gen.py` on the
  360M and on the 1.7B, run alone (12 prompts and the two malformed tables each, 0 failures), and the emitted C still
  has `par_att`'s two joins (`..._par_att_j76` and `_j79`).
- `bend-ml-llama` is not republished: the package is `llama/main.bend` and what it imports (tensor-array only), unchanged
  since 0.2.0.0 was published on 2026-10-21. `llama/load.bend` changed, but it is the demos' loader and never imported
  from `main.bend`, so it is not in the package. The same change in `main.bend`'s loader waits for the next release.

## Loading without a zero tree; the unrolled dot product; where a bang's millisecond goes (2026-11-01)

Three measurements on an idle machine (load 0.3-1.2 before each block; idle agent processes, `codex` and `claude`
under 3% CPU, flagged by the preflight), Bend 2.0.39, 1 thread pinned with `taskset -c 3` and 16 threads with
`+RTS --threads 16 -RTS`, 7 alternated rounds in a fresh shuffled order, then 3 more rounds from rebuilt binaries in
the swapped order. Medians (min-max). Raw rows in `bench/2026-11-01-load-perf/`.

- **Loading (kept).** `load_tree`, in `load.bend` and in `main.bend`, built a `TA.Bands.zeros` tree only to match its
  shape, and dropped its zero-filled arrays unread: a zeroed copy of every weight matrix. It now walks the band
  depth `d` itself and builds the same tree (bend-ml found the same in its GPT-2 demo the same day). `demo/gen`, one
  token from "Once upon a time", "weights loaded in" by the program's own clock, in seconds:

  | model | threads | before | after | change | instructions/u before → after | wall, 1 token |
  |---|---|---|---|---|---|---|
  | 135M | 1 | 0.275 (0.267-0.286) | 0.204 (0.203-0.208) | -26% | 10.32 → 8.98 G | 0.66 → 0.60 s |
  | 135M | 16 | 0.335 (0.327-0.348) | 0.257 (0.251-0.264) | -23% | 11.95 → 10.29 G | 0.51 → 0.43 s |
  | 360M | 1 | 1.036 (1.018-1.086) | 0.778 (0.771-0.798) | -25% | 29.72 → 25.16 G | 2.03 → 1.78 s |
  | 360M | 16 | 1.088 (1.080-1.115) | 0.844 (0.821-0.847) | -22% | 32.66 → 25.93 G | 1.42 → 1.18 s |
  | 1.7B | 1 | 3.837 (3.827-3.857) | 3.037 (3.028-3.065) | -21% | 126.2 → 112.2 G | 8.28 → 7.55 s |
  | 1.7B | 16 | 3.876 (3.823-3.908) | 3.031 (3.002-3.048) | -22% | 131.4 → 113.0 G | 4.89 → 4.03 s |

  The rebuilt, order-swapped check gave the same: 135M 0.268 → 0.203 and 0.330 → 0.257 s, 360M 1.011 → 0.750 and
  1.063 → 0.833 s. Peak memory does not move (the zero tree was freed before the next tensor). Every run gave the same
  token and logit bits as before, and `make bits` passes (0 failures). The `load.bend` half shipped in v1.4.2
  (`543d04c`, the two entries above); the `main.bend` copy is the package's loader of the F32 copies
  (`demo/layer_test`), not timed here; it changes `bend-ml-llama`'s code, so it ships with the next republish.
- **The unrolled dot product (pending a tensor-array release).** bend-ml's `dotg` unrolled by four (bend-ml commit
  `cf00ab1`, after tensor-array 0.1.19.0, not on BendHub yet), measured with a local copy of
  `bend-ml-tensor-array@0.1.14.0` carrying that one change and this branch's imports pointed at it, outside the
  repository (nothing committed). ms per generated token, 32 tokens, the program's own clock:

  | model | threads | 0.1.14.0 | with the unrolled `dotg` | change | instructions/u |
  |---|---|---|---|---|---|
  | 135M | 1 | 116.4 (112.2-124.2) | 81.4 (79.9-82.9) | -30% | 66.5 → 56.3 G |
  | 135M | 16 | 52.4 (50.8-54.2) | 54.0 (52.7-54.4) | +3% | 74.6 → 64.5 G |
  | 360M | 1 | 275.8 (274.9-281.4) | 202.0 (199.7-203.2) | -27% | 174.7 → 146.8 G |
  | 360M | 16 | 101.5 (99.1-103.4) | 101.4 (100.2-103.5) | 0% | 191.8 → 165.0 G |

  Rebuilt and swapped: 116.4 → 80.8 and 272.6 → 199.4 ms on one thread; 52.9 → 54.9 and 101.6 → 103.6 ms on 16. The
  ids and the logit bits are the same in every run, and `bits.py check` passes on the experiment's `forward` and `gen`.
  One thread gains 27-30%, more than bend-ml's own one-thread product (26.7 → 20.0 ms, -25%); 16 threads, bound by
  memory bandwidth, gain nothing, and the 135M may lose 2-4% there (the rebuilt ranges do not overlap: 52.8-53.4
  against 54.0-55.1). To take it, llama.bend moves to the tensor-array release that carries the unrolled `dotg`, and
  this is measured again on that pin, the 16-thread 135M first.
- **The GPU path's fixed millisecond (measured, no fix).** `nsys` (CUDA trace with unified-memory faults) on
  `demo/gen_gpu`, 135M, 8 tokens (1,329 bangs over 11 positions, 121 a position), and 360M, 6 tokens (1,158 bangs).
  Each bang is one round of the runtime's five kernel launches and one `cuCtxSynchronize`: 6,640 launches for 1,329
  syncs, so the device never needed a second round. Medians over the second half of the run, weights resident, µs:

  | | 135M | 360M |
  |---|---|---|
  | `cuLaunchKernel`, each (5 a bang) | 3.9 (mean) | — |
  | kernel 0 (pass 0, 1 block) | 645 | 657 |
  | of which under GPU page-fault handling | 588 | — |
  | kernel 1 (pass 0, 128 blocks) | 282 | 462 |
  | kernel 2 / kernel 3 / kernel 4 | 1 / 69 / 6 | 1 / 89 / 6 |
  | first launch to last kernel's end | 1,042 | 1,280 |
  | host time between two bangs | 572 | 668 |

  The launches take about 20 µs a bang and the sync adds nothing beyond waiting for the kernels: the millisecond is
  device time. Its fixed part is kernel 0, the one-block pass that starts the bang: about 650 µs on both models and
  every product size (630-670 for q·k·v, o, gate·up and down on the 135M), 92% of it spent servicing GPU page faults
  (88 faults a bang on about 11 distinct 4 KB pages, the pages the host wrote since the last bang: the input vector and
  the heap blocks the host's allocator reused). Kernel 1 is the product itself and grows with the model. Between two
  bangs the host also takes back about 14 pages a bang (CPU faults). So the fixed cost is managed memory moving the
  host's writes to the device, in the runtime (`cuMemAllocManaged` with the device as preferred location, no prefetch),
  not launch overhead or synchronization. Nothing in Bend code reaches it: the products that read one vector are
  already stacked (four bangs a layer), and the remaining ones depend on each other. A runtime that prefetches the
  dirty pages, or keeps the frontier's inputs in device memory, is what would remove it; that is an upstream question,
  not a llama.bend change.

## bend-ml-tensor-array 0.1.19.0 and bend-ml-tensor-gpu 0.1.5.1 (2026-11-01)

- The package, the demos' loader and the GPU path import `bend-ml-tensor-array@0.1.19.0` (the unrolled `dotg`, `read_l`
  without the reverse) and `bend-ml-tensor-gpu@0.1.5.1` (0.1.2.1's products on 0.1.19.0). `read_l` now reads from the
  last index down, so its three callers in `main.bend` (the scores, the weighted sum, the law `read_len`) start at the
  last index; the list they get is the same, in index order, and `read_len`'s base case no longer needs `rev_len`,
  which 0.1.19.0 dropped. With the package loader's fix (`load_tree` walking the band depth, above) this changes
  `bend-ml-llama`'s code.
- Checks: `make laws` (`ALL PROOFS CHECK` from bend and `--verdict`, both bad programs rejected), `make bits` on 16
  threads and on one (every output identical: the unrolled `dotg` keeps the order of each sum), `make check` (0
  failures, the thread probe at 1.00 and 6.95 cores), `make bench-gpu` and `GPU=off scripts/bench.sh` (transformers'
  tokens).
- Per token, the measurement the entry above asked for, on the real pin: `demo/gen` built from `e4e3b3f` (0.1.14.0)
  and from this change, 32 tokens from "Once upon a time", ms by the program's own clock, 7 shuffled alternated rounds
  per model and thread count, the 16-thread 135M first; load 1.1-1.5 before each round, mains power, `performance`
  profile, CPU 3's sibling idle, `codex` and `claude` processes present but idle (the preflight flags them). Medians
  (min-max); raw rows in `bench/2026-11-01-tensor-array-0.1.19/`:

  | model | threads | 0.1.14.0 | 0.1.19.0 | change |
  |---|---|---|---|---|
  | 135M | 16 | 53.7 (52.3-54.7) | 54.5 (53.2-55.5) | +1% |
  | 135M | 1 | 109.8 (100.1-120.0) | 76.3 (75.7-78.3) | -30% |
  | 360M | 16 | 97.9 (96.2-100.5) | 100.4 (97.8-101.8) | +3% |
  | 360M | 1 | 269.9 (265.8-273.6) | 194.6 (191.5-195.8) | -28% |

  The same ids and logit bits in every run. One thread gains what the local copy predicted (-27% to -30%); on 16
  threads, bound by memory bandwidth, the new pin is 1-3% slower, inside overlapping ranges this time, so I read it as
  no gain and possibly a small loss. I take the pin: one thread is much faster, 16 threads about the same, and the
  package moves to the tensor-array that bend-ml supports now.

## The plain-Bend loader reads model.safetensors (2026-11-01)

- `llama/main.bend`'s loader (`load_model`, `load_lw`) reads every tensor from `hf/model.safetensors` at `w/st.txt`'s
  offsets, as `load.bend` and `gpu.bend` have since 2026-10-25, but in plain Bend: `File.read_at` in 1 MB blocks,
  two bytes per number written straight into the band's array as the F32 whose upper half they are (exact). No
  foreign code, so `--verdict` still checks the file. `File.read_at` takes a U32 offset, so a tensor must lie in the
  file's first 4 GiB (the 1.7B's file is 3.4 GB); each tensor's span is checked against the file's size first, and a
  short or wrong `w/st.txt` stops the program with a message. The API is unchanged; `load_lw` reads `w/st.txt` itself.
- `make prep` no longer writes the F32 copies (`F32=0` is the default): nothing here reads them. `F32=1` still
  writes them for `bend-ml-llama@0.2.0.0`, whose loader reads `w/<name>.bin`; `prep --check` verifies them only then.
- The same numbers: `layer_test` built before and after gives byte-identical output on the three cases of the 135M,
  the 360M and the 1.7B (16 threads; the 135M also on one), and the same with a model directory holding only
  `hf/`, `cfg.txt` and `w/st.txt`. `make check` (laws and `--verdict`, the layer test against transformers),
  `make bits` on 16 threads and on one (identical), `test_gen` on the 360M and the 1.7B (0 failures each), and
  `par_att`'s two joins still in the C. No timing (busy machine).
- The package changes (`llama/main.bend`), so the next `bend-ml-llama` is 0.2.1.0: the API is the same, but a
  model directory needs `w/st.txt` (`prep.py --index` for one prepared before 2026-10-25). Not published yet; the
  READMEs keep `0.2.0.0` until it is.

## Chat template and sampling (2026-11-01)

### The chat template

- Source: `chat_template` in `tokenizer_config.json` of `HuggingFaceTB/SmolLM2-135M-Instruct` (`12fd25f7`),
  `-360M-Instruct` (`a10cc151`) and `-1.7B-Instruct` (`31b70e2e`), the same text in the three; I downloaded only that
  file, `tokenizer.json` and `generation_config.json` (2 MB), no weights. Their `tokenizer.json` is the base models'
  file byte for byte (sha256 `9ca9acdd...`), so the template runs on the tokenizer already in `data/<MODEL>/hf`.
  `reference/models.py` pins the three revisions and the template text; `test_chat.py --hub` downloads the 4 KB
  config again and checks the text (network, so not in `make check`).
- The template: each message is `<|im_start|>role\ncontent<|im_end|>\n`, a default system message ("You are a
  helpful AI assistant named SmolLM, trained by Hugging Face") comes first when the first message is not a system one,
  and `<|im_start|>assistant\n` opens the answer. `tokenizers` matches the special tokens (ids 1 and 2, no lstrip or
  rstrip) before the pre-tokenizer, so the ids are `1, encode(role + "\n" + content), 2, encode("\n")` per message:
  `demo/tok.bend`'s `chat_ids` builds exactly that on `encode_text`.
- `reference/test_chat.py`: 13 conversations (system or not, several turns, an empty message, an empty system message,
  a system message after the first, a `tool` role, newlines, tabs, accents, CJK, emoji, code), each with and without
  the generation prompt, against `apply_chat_template(tokenize = True)`: 26 of 26 identical.
- Two differences, left as they are: `transformers` refuses an empty conversation, where `chat_ids` gives the
  generation prompt alone; a special token written inside a message is matched by `tokenizers` and encoded as text by
  Bend (the tokenizer's old limit).
- `gen --chat "message" n` wraps the prompt as one user turn and stops after `<|im_end|>` (id 2) as well as id 0. The
  instruct weights are not prepared: that needs a `models.py` entry and `make prep` (the 135M-Instruct is 269 MB), left
  for later, so a chat runs on a base model for now.

### Sampling

- `llama/main.bend`'s `sample(xs, temp, k, p, u)`, in this order, each step one F32 operation: the `k` largest logits
  in one pass over the list (a sorted list of at most `k`; a value at or below the smallest kept costs one
  comparison), ties in id order; weights `exp(v/temp - top/temp)`, `top` the largest; `Z` their sum in order; top-p
  keeps each candidate whose cumulative weight before it is below `p·Z` (the first always); the draw is the first kept
  candidate whose cumulative weight is above `u·Zp`, the last kept one if rounding leaves none.
- Against `transformers`: the same three filters, but top-k runs on the raw logits and the temperature after it
  (`transformers` divides first; the sets differ only if the division makes a tie at the k-th value), and top-p works
  on unnormalized weights with the same rule (the smallest prefix whose mass reaches p). Token-level equality with
  `transformers`' sampler is not possible anyway: its random numbers are PyTorch's.
- The generator is a hash, Chris Wellons' lowbias32: draw `n` of a seed is the top 24 bits of
  `hash32(hash32(seed) + n)` times 2^-24, exact in F32, in [0, 1). Nothing is kept between draws, so the n-th
  generated token always uses draw n.
- Bit-identical in Python: Bend's `F32.exp` compiles to `(f32)exp(x)`, the C library's double `exp` rounded to F32
  (read in the emitted C), which `math.exp` (the same libm) and `np.float32` repeat; the C is built with `-std=c11 -O3`
  and no `-march`, so nothing is fused into an FMA. `reference/sample_ref.py` is the twin.
- `gen <dir> "prompt" n <temp> <top_k> <top_p> <seed>`: `temp 0` is greedy, `top_k >= 1` and `0 < top_p <= 1` are
  required. The greedy path is the old `argmax` call, unchanged: `make bits` identical on the 135M, `test_gen` passes
  on the 135M, 360M and 1.7B.
- **Law `sample_below`**: with at least one logit, the drawn id is below their number. The proof never looks at an
  F32: every comparison is a `Bool` the lemmas range over. Two mutations checked that it is not vacuous: an insertion
  that stores `i + 1`, and a draw that falls back to id 3 on an empty list, are both rejected. `--verdict` passes.
- `reference/test_sample.py` (in `make check`): `demo/sample_test.bend` draws 180 times from logits made by the hash
  (16 cases, 1 to 49,152 logits, with and without ties, `k` from 1 to above the vocabulary, `p` from 0.05 to 1, `temp`
  from 0.01 to 100): every id and logit bit equal to the Python twin's. On the 135M with `GEN_CANDS=1`, 6 runs (5
  prompts and one chat, 92 draws): every draw equal to the twin's on the candidates Bend printed, and the candidates
  the top-k of `transformers`' logits for the same tokens within 9.7e-6; the same seed gives the same 16 tokens on one
  thread and on the default count; temp 0 gives `gen.json`'s greedy tokens; five invalid settings are refused.
- What the test does not see: it compares choices. A tie-order mutation in the twin fails 7 of the 16 synthetic
  cases, but replacing the twin's `exp` with NumPy's F32 `exp`, or its `<` with `<=` in the draw, changes no draw here:
  an ulp in a weight rarely moves a choice.
- Not done: sampling on the GPU path (`gen_gpu.bend` stays greedy); no timing (the machine was busy), so the cost of the
  top-k pass, which grows with `k`, is not measured.
- `make lint`: 0 findings, 12 suppressed. Of the two new `eager_branch` findings, `bytes_eq` (the chat template's role
  check) now stops at the first difference, and `below` is suppressed: it only appears in the laws' types.

## v1.5.0 release (2026-11-01)

- What it holds: the package loader without the zero tree and the move to `bend-ml-tensor-array@0.1.19.0` and
  `bend-ml-tensor-gpu@0.1.5.1` (the entries above), the plain-Bend loader reading BF16 from `model.safetensors` with
  `F32=0` the default, and the chat template and seeded sampling with the law `sample_below`. The three branches were
  rebased on `devel` in that order (only `NOTES.md` and `load_tree` conflicted: the BF16 loader's `load_tree` now walks
  the band depth too) and each merged after its gates.
- A minor by bend-ml's `docs/VERSIONING.md`: sampling, the chat template and the safetensors loader in the package are
  new capabilities. `bend-ml-llama` goes to 0.2.1.0: new API (`sample` and its helpers, the law), the existing
  signatures unchanged, but a model directory now needs `w/st.txt` (`prep.py --index` for one prepared before
  2026-10-25).
- The checklist on `0ebd135`, Bend 2.0.39, a busy machine for the checks (the timings above were taken idle): `make
  laws` (`ALL PROOFS CHECK` from bend and from `--verdict`, both bad programs rejected with their own error), `make
  check` on the 135M (0 failures, `test_chat` 26 of 26 and `test_sample` included, the thread probe on 1 and about 7
  cores), `make bits` on 16 threads and `BENDRTS="--threads 1" make bits` (every output identical),
  `reference/test_gen.py` on the 360M and, alone, on the 1.7B (12 prompts and the two malformed tables each, 0
  failures), `make bench-gpu` and `GPU=off` (transformers' tokens, on the pin move), and the emitted C has `par_att`'s
  two joins (now `..._par_att_j83` and `_j86`). `make lint`: 0 findings, 12 suppressed.
- BENCHMARK.md keeps v1.4.1's tables with their baselines and gains a section on 0.1.19.0's per-token change (one
  thread 17-30% faster, 16 threads the same within -2% to +3%), measured idle; the README's section 04 says the same.
- Published `bend-ml-llama@0.2.1.0`, hash `0x171194e0c744bf1ffdcc47ea33747d37`, from `llama/main.bend` (2 files: it and
  its `LICENSE`; it imports `bend-ml-tensor-array@0.1.19.0` only). From a scratch folder, `demo/forward.bend` importing
  the published package and loading with its own plain-Bend loader (no `load.bend`) passes `reference/test_forward.py`
  on the 135M (0 failures, logits within 1.04e-5 of transformers, the same argmax) and gives output byte for byte
  identical to the repository's `forward` with `load.bend`. The READMEs import 0.2.1.0.

## Bend 2.0.40 (2026-11-06)

- The pin moves from 2.0.39 to 2.0.40 (`scripts/bump_bend.sh 2.0.40`: the two Linux SHA256 are the release's asset
  digests). `llama/load.bend` moves to `bend-ml-binary-read@0.2.0.1`: 2.0.40 removed the runtime's internal pread
  binding that 0.2.0.0's JavaScript lane called (bendlang/bend#2063), and 0.2.0.1 reads through `fs` as Base does.
  The published `bend-ml-llama` does not import the loader, so it needs no new version.
- The checklist (`docs/release.md`, section 2) on 2.0.40, a busy machine, so no timing here is a measurement: `make
  laws` (`ALL PROOFS CHECK` from bend and from `--verdict`), `make check` on the 135M (0 failures), `make bits` on 16
  threads and on one (every output identical), `reference/test_gen.py` on the 360M and on the 1.7B (12 prompts and
  the two malformed tables each, 0 failures), `make bench-gpu` and `GPU=off` (transformers' tokens), and the emitted C
  still has `par_att`'s two joins (now `..._par_att_j0` and `_j3`).
- The release notes fix none of CLAUDE.md's pitfalls. One regression upstream that touches this project: the BPE
  tokenizer (bend-ml-bpe-tokenizer 0.1.3.0) runs about 9% more instructions on 2.0.40, the same tokens; bend-ml's
  NOTES has its cause (bendlang/bend#1978 and #2036). BENCHMARK.md and the README keep their 2.0.39 numbers, dated,
  until the next run on an idle machine.

## tensor-array 0.1.20.0 and tensor-gpu 0.1.5.2 (2026-11-06)

- `llama/main.bend`, `load.bend` and `gpu.bend` import `bend-ml-tensor-array@0.1.20.0` (bend-ml v1.10.0: the law
  `matvec_l_len`, only lines added, every def's code and bits unchanged) and `gpu.bend` `bend-ml-tensor-gpu@0.1.5.2`
  (0.1.5.1's code on 0.1.20.0). No code here changes.
- The checklist (`docs/release.md`, section 2) on Bend 2.0.40, a busy machine, so no timing here is a measurement: `make
  check` with `make laws` first (`ALL PROOFS CHECK`, both bad programs rejected), every check 0 failures; `make bits` on 16
  threads and on one (23 outputs identical to the saved bits); `reference/test_gen.py` on the 360M and on the 1.7B (12
  prompts and the two malformed tables each, 0 failures); `make bench-gpu` and `GPU=off` (transformers' tokens); the
  emitted C still has `par_att`'s two joins (`..._par_att_j0` and `_j3`).
- `bend-ml-llama@0.2.1.0` on BendHub still imports tensor-array 0.1.19.0, so `llama/README.md`'s usage block keeps
  0.1.19.0 (a program must import the version the package does, or the `Mat` types differ). bend-ml-llama's next version
  carries 0.1.20.0, and its README moves then.

## Idle round on Bend 2.0.40 (2026-11-07)

An unattended night on the idle machine (started after five quiet minutes: load 0.01, the open agent sessions idle at
0.9% of a CPU, mains power, `performance` profile), the same kit as 2026-10-24's, at `4ae89bd`.

- **2.0.39 against 2.0.40, the same commit**, the cross-system harness, 5 alternated rounds, 32 tokens of the 135M from
  "Once upon a time": a token takes 79.5 ms on one thread with 2.0.40 against 80.1 with 2.0.39 (ranges 77.9-80.9 and
  79.1-81.7) and 53.1 against 51.7 on 16 (52.6-54.1 and 50.5-53.0): the ranges overlap both ways, so no change in a
  token's cost (2.7% slower on 16 threads, within noise). The run that loads the model and generates one token is
  faster: 0.42 s against 0.49 on one thread and 0.36 against 0.42 on 16, the ranges apart. The same tokens with both,
  and the same as transformers', llama.cpp's and candle's. Peak memory 675 / 718 MB (1 / 16 threads), as with 2.0.39.
- **The baselines the same night**, the same versions as `BENCHMARK.md`: transformers 26.4 / 21.5 ms, llama.cpp 23.8 /
  13.9, candle 26.6 / 30.5 (1 / 16 threads), within 5% of 2026-11-01. llama.bend is 3.3 times slower than llama.cpp on
  one thread (5.0 on 2026-11-01, before v1.5.0's unrolled dot product) and 3.8 times on 16 (3.8). One of
  transformers' 16-thread rounds came out negative (its one-token run slower than its 33-token run).
- **Hardware counters** (`perf stat`, 33 tokens, 3 alternated rounds, one thread pinned): 2.0.40 runs 6.4% fewer
  instructions (53.56 G against 57.24 G), 5.7% fewer cycles and 0.9% fewer cache misses. A token's cost does not move,
  so the gain is in the fixed part of the run, which the one-token times above show; I did not split it further (the
  load reads the BF16 weights through `bend-ml-binary-read`). The BPE tokenizer's regression on 2.0.40 (about 9% more
  instructions, bendlang/bend#2081 and #2082) is not separated here: the whole program got faster.
- **128 tokens by the program's own clock** (the kit's generation segment, 5 rounds), against 2026-10-24 (2.0.39 at
  `aae14b4`; the code and the compiler both changed since):

  | model | 16 CPU threads, 10-24 → 11-07 | GPU, 10-24 → 11-07 |
  |---|---|---|
  | 135M | 60.5 → 60.1 (ranges overlap) | 178.9 → 182.1 (+1.8%, ranges apart) |
  | 360M | 107.3 → 107.3 (ranges overlap) | 230.6 → 227.8 (-1.2%, ranges apart) |

  The two GPU moves are between sessions, inside what I see from session to session on this machine, and point in
  opposite directions. Every run gave transformers' tokens.
- The README carries the 135M comparison, the 2.0.39 A/B and the GPU line; `BENCHMARK.md` has a section for this run,
  and its 2026-11-01 tables stay as they were. `bench/history.md` gets its 2.0.40 line when `scripts/bench_compare.sh`
  runs on an idle machine: the night ran the harness, whose clock is a different one.

## v1.5.2 and bend-ml-llama 0.2.1.1 (2026-11-07)

- Published `bend-ml-llama@0.2.1.1`, hash `0x38fb11cd7a7a90c5e461f41d9ba5721d`, from `llama/main.bend` (3 files: it, its
  `LICENSE` and its README, which `--publish` sends since Bend 2.0.40). Its only change from 0.2.1.0 is the import,
  `bend-ml-tensor-array@0.1.20.0` (a law added, every def's code and bits unchanged), so a program that imports
  tensor-array 0.1.20.0 and the package gets one `Mat`; hence the fourth number. The READMEs import 0.2.1.1, and
  `llama/README.md`'s usage block moves to 0.1.20.0 with it.
- From a scratch folder, `demo/forward.bend` importing the published package and loading with its own plain-Bend
  loader (no `load.bend`) passes `reference/test_forward.py` on the 135M (0 failures, logits within 1.04e-5 of
  transformers, the same argmax) and gives output byte for byte identical to the repository's `forward` with
  `load.bend` (7,372,549 bytes on `fwd0`'s ids).
- The checklist (`docs/release.md`, section 2) on Bend 2.0.40 at `b78ff70`, a busy machine: `make check` with `make
  laws` first (`ALL PROOFS CHECK`, both bad programs rejected with their own error, every check 0 failures, the thread
  probe on 1.00 and 7.41 cores); `make bits` on 16 threads and on one (23 outputs identical to the saved bits);
  `reference/test_gen.py` on the 360M and on the 1.7B (12 prompts and the two malformed tables each, 0 failures); the
  emitted C still has `par_att`'s two joins (`..._par_att_j0` and `_j3`).

## Generation without the activations on one band (2026-11-12)

`forward_gen` left every layer's activations empty only when the model was in more than one band. On one band it kept
them, a choice of 2026-10-16 on Bend 2.0.37, when leaving them out had measured 4 to 11% slower on one thread. It now
leaves them empty always (`forward.go(False{}, ..)`): generation never reads them. The ids and the logit bits do not
move: `make check`, `make bits` on 16 threads and on one (23 outputs identical), and `reference/test_gen.py` on the
360M and on the 1.7B, on one thread and on the default count (0 failures).

- **On the idle machine** (an unattended night started after five quiet minutes, mains power, `performance`; Bend
  2.0.40, `bc50732` against `a76390e`; one thread pinned to a performance core, alternated shuffled rounds; ms per
  token by the program's own clock as median and range, and the whole run's user-mode instructions):

  | model, tokens | rounds | kept | left empty | time | instructions |
  |---|---|---|---|---|---|
  | 135M, 48 | 7 | 78.4 (76.1-80.5) | 75.6 (72.4-76.7) | -3.6% | -2.3% |
  | 360M, 32 | 7 | 190.9 (190.0-192.4) | 191.7 (189.5-193.8) | +0.4% | -1.5% |
  | 1.7B, 16 | 5 | 923.8 (919.3-940.3) | 889.3 (884.0-903.7) | -3.7% | -0.6% |

  The 135M is faster in each of its 7 rounds, with the two ranges touching; the 360M is the same; the 1.7B's ranges
  are apart. On 16 threads, where both programs run the same code, nothing moves (55.6 and 55.6, 99.2 and 98.9, 274.9
  and 283.2 ms, every pair of ranges overlapping). Over 128 tokens of the 1.7B the benchmark's harness gives 940
  against 869 ms (-7.6%): by the program's own clock a token with the activations kept grows 0.43 ms per cached
  position, and 0.14 with them empty.
- **It is not where clang put the loops.** Both programs rebuilt from their emitted C with `-falign-loops=64` give the
  same gaps (135M -2.5%, 360M +1.0%). That was the cause the 2026-10-16 entry found on 2.0.37.
- **Why the gain is smaller than the work removed.** In two flat profiles of the 135M the work outside the product
  falls from 4,247 M to 2,468 M cycles (`term_drop` from 1,303 M to 410 M), and the product, the same instructions in
  both, rises from 14,978 M to 15,772 M.
- **The gain depends on what else the machine is doing.** A second idle round the same night ran the two programs
  in alternated blocks with the screen still and with it changing every frame (a desktop notification replaced about
  30 times a second, nothing else running), one thread, three blocks of each:

  | model, tokens | screen | kept | left empty | |
  |---|---|---|---|---|
  | 135M, 48 | still | 77.7 (76.1-78.5) | 75.0 (74.2-76.2) | -3.5% |
  | 135M, 48 | changing | 79.2 (78.5-79.4) | 66.9 (66.9-66.9) | -15.5% |
  | 360M, 32 | still | 189.3 (186.8-191.8) | 191.3 (184.7-192.3) | +1.0% |
  | 360M, 32 | changing | 193.8 (193.4-194.6) | 175.5 (175.4-176.9) | -9.5% |
  | 1.7B, 16 | still | 912.3 (911.7-924.6) | 879.3 (860.5-893.2) | -3.6% |
  | 1.7B, 16 | changing | 879.0 (878.5-879.3) | 782.8 (781.2-784.4) | -10.9% |

  The core runs at the same frequency in both states. With the screen changing, a read that misses the L2 waits less:
  on the 135M the product costs 13.1 G cycles in one program and 13.2 G in the other, instead of 15.0 and 15.8. The
  program that keeps the activations loses that outside the product: it writes each new list into memory it has not
  touched for a whole token and `term_drop` walks them all at the end, and once other cores use the shared cache
  those reads go to memory (its cycles stalled on an L3 miss go from 0.5 G to 2.2 G; the other program's stay at 0.3
  to 0.5 G). I did not find what in the processor makes the difference; a process that only wakes 60 times a second,
  a ping or a file being written do not. A diagnosis I took on 2026-11-11 while working on the machine had said 8 to
  15% on the three models: it was the second state, and I had read it as the result.
- `BENCHMARK.md` and the README keep the idle protocol's numbers, which are the still screen's. Raw rows:
  [`bench/2026-11-12-activations/`](bench/2026-11-12-activations/).

## The band depth follows the thread count and the model's width (2026-11-12)

The model was cut into bands only above two threads: `depth_for` gave one band up to two threads and 16 above. The
first idle round of the night took the thread curve of `a76390e` (ms per token, medians of 5 rounds, 3 for the 1.7B,
and the cores the run used):

| threads | 1 | 2 | 4 | 8 | 12 | 16 | 22 |
|---|---|---|---|---|---|---|---|
| 135M, 40 tokens | 76.2 | 76.2 | 50.8 | 48.7 | 54.0 | 54.8 | 58.9 |
| 360M, 40 tokens | 192.1 | 193.8 | 100.1 | 92.7 | 97.2 | 102.1 | 108.5 |
| 1.7B, 16 tokens | 882.9 | 875.3 | 334.4 | 306.4 | 273.5 | 284.5 | 267.5 |
| cores used, 135M | 1.00 | 1.00 | 2.58 | 4.07 | 5.56 | 7.25 | 9.41 |

Two threads ran on one core: the second had no band to take. And the 135M and the 360M were fastest on 8 threads,
with 16 threads 12% and 10% slower and the runtime's default of 22 slower still.

- **A sweep of threads against a fixed depth** (builds with the depth forced to 1 to 5; a diagnosis, taken while I
  was working on the machine, one or two runs a cell; [`bench/2026-11-12-band-depth/sweep.tsv`](bench/2026-11-12-band-depth/sweep.tsv))
  put the best depth of the two narrow models at as many bands as threads on 2, 4 and 8 threads and at 8 bands on 3
  and 6, with 16 bands best from 12 threads on. The 1.7B wants two bands on two threads and 16 or more from three on:
  with as many bands as threads it lost 18% on three threads and 11% on six (449 against 381 ms, 320 against 287). Its
  bands are large next to a fork, and more bands than threads let the threads even out on this processor, whose
  cores are not all the same.
- **The rule**, `depth_in(c, threads)`, which the loaders call: one thread, one band; two threads, two bands; from
  three threads on, 16 bands for a model at least 1024 wide, and for a narrower one 4 bands on four threads, 8 on
  three and on five to eight, 16 beyond. `depth_for(threads)` keeps its signature and is the narrow model's rule. The
  embedding still gets one level more than the layers.
- **Measured by the protocol** in the night's second idle round, `a76390e` against `336819b`, medians of 5 alternated
  rounds (3 for the 1.7B), ms per token, old → new:

  | threads | 135M, 40 tokens | 360M, 32 tokens | 1.7B, 16 tokens |
  |---|---|---|---|
  | 1 | 76.3 → 76.5 | 193.7 → 192.5 | 905.3 → 889.0 |
  | 2 | 76.3 → 52.2 (-31.6%) | 193.8 → 112.8 (-41.8%) | 896.9 → 457.8 (-49.0%) |
  | 3 | 55.2 → 51.2 (-7.3%) | 106.8 → 105.9 (-0.8%) | 379.9 → 377.8 |
  | 4 | 50.8 → 46.2 (-9.1%) | 99.5 → 89.5 (-10.0%) | 333.7 → 334.3 |
  | 6 | 49.8 → 47.6 (-4.4%) | 94.0 → 95.1 (+1.1%) | 286.0 → 289.5 |
  | 8 | 49.1 → 45.7 (-6.9%) | 92.1 → 90.6 (-1.6%) | 308.0 → 306.5 |
  | 12 | 53.2 → 53.4 | 96.2 → 95.7 | 264.6 → 267.6 |
  | 16 | 54.9 → 54.6 | 100.1 → 99.6 | 281.1 → 282.3 |
  | 22 | 58.6 → 57.4 | 105.4 → 105.2 | 271.3 → 270.3 |

  The rows with a percentage are the ones whose depth changed; their ranges are apart, except the 360M on 6 threads,
  whose two ranges overlap. Two threads now use 1.62 to 1.67 cores. Where the depth is the same the two programs
  agree within 1.2% with overlapping ranges (2.1% for the 135M on 22 threads), except the 1.7B on one thread, 1.8%
  apart over 3 rounds with the same instructions in both: that is the spread of this measurement on the 1.7B, not a
  gain.
- **The fastest count** is now 8 threads for the 135M (45.7 ms; 46.2 on 4), 16% under its 16 threads and 20% under
  the 22 the runtime takes when nothing is asked; 4 threads for the 360M (89.5; 90.6 on 8), 10% and 15% under; 12 or
  22 for the 1.7B. The README says how to ask for a count.
- **Not taken**: the 1.7B on 8 threads was 6% faster with 32 bands in the sweep (277 against 296 ms, twice) and 2%
  faster with 4 bands on four threads (once), but 32 bands lose on 12 and 16 threads, and I have no rule to state for
  it.
- **The bits are the same at every depth**: `make bits` on 1, 2, 3, 4, 8, 16 and 22 threads (23 outputs identical
  each time), `make check`, the laws with `--verdict`, and `reference/test_gen.py` on the 360M and on the 1.7B on 2,
  4 and 8 threads (0 failures). The emitted C keeps `par_att`'s two joins. Raw rows:
  [`bench/2026-11-12-band-depth/`](bench/2026-11-12-band-depth/).

## The instruct checkpoints (2026-11-12)

`reference/models.py` now names SmolLM2-135M-Instruct, SmolLM2-360M-Instruct and SmolLM2-1.7B-Instruct as models
(`MODEL=smollm2-135m-instruct` and so on), at the revisions `INSTRUCT` pinned on 2026-11-01 for the chat template.
Nothing under `llama/` or `demo/` changes: the three have their base models' architectures (the same `cfg.txt` line)
and the same `tokenizer.json` (sha256 9ca9acdd...), with other weights, so `--chat` now has models trained to answer.

- **`make check` with each of the three**: 0 failures in every test, as on the base models. The logits are within
  4.0e-6, 1.4e-5 and 6.2e-5 of the largest logit on the 11 prompts, with the same argmax at the 88 positions, and the
  twelve greedy prompts give `transformers`' tokens and text.
- **One chat turn against transformers**, new: `reference/chat_gen_ref.py` writes, for twelve messages, the ids of
  `apply_chat_template` (one user turn, the template's default system message, the assistant's turn opened) and what
  `generate` answers in up to 32 greedy tokens, stopping after `<|im_end|>` (id 2) or the end-of-text token (id 0);
  `reference/test_chat_gen.py` compares `gen --chat` with it: the prompt ids, the generated ids and the text
  identical, the chosen logits within 1.4e-6, 2.6e-6 and 1.4e-6 on the three instruct checkpoints. It is in `make
  check`, so the base models run it too, where the answer is the template's text continued (the base 135M: 0
  failures).
- **An instruct checkpoint's `config.json` names `<|im_end|>` as its end token**, and `gen` stops a plain prompt after
  id 0 only, so `gen_ref.py` now names id 0 in `generate`. The base models' references do not move (the 135M's
  `gen.json` is byte for byte what it was).
- What the answers look like: to "What is the capital of France?", the 135M-Instruct and the 360M-Instruct say "The
  capital of France is Paris."; to "What is 2 + 2?" the 360M-Instruct says "2 + 2 = 4." and the 135M-Instruct starts
  an essay; asked for a haiku about the sea the 360M-Instruct writes "The waves below, / A gentle lullaby, / The sea's
  eternal song."; and only the 1.7B-Instruct translates "good morning" to Portuguese ("'Good morning' translates to
  'Bom dia' in Portuguese."). A chat turn on the 1.7B-Instruct took 13 to 25 s here, on a machine busy with other
  tests, so that is no measurement; most of it is the 33 to 52 prompt tokens, which run one position at a time.
- Left for the chat: several turns and a system message of one's own on `gen`'s command line (the template in Bend
  already takes them), and keeping the key/value cache between turns.

## The package holds the tokenizer and the generation loop (2026-11-12)

Until today `bend-ml-llama` was `llama/main.bend` alone, and a program that wanted to go from a prompt to tokens had
to copy about 1,000 lines from `demo/`: the tokenizer, the chat template and the generation loop. I moved them into
`llama/` as files of the package. `llama/main.bend`, `load.bend` and `gpu.bend` did not change.

- **What moved.** `demo/tok.bend` and `demo/unicode.bend` became `llama/tok.bend` and `llama/unicode.bend` (`git mv`;
  the command line the tests drive is `demo/tok.bend` again, 96 lines on the library). The loop of `demo/gen.bend`
  (`Pick`, the choice of a token, the stop rule, `loop`) became `llama/gen.bend`; `demo/gen.bend` keeps the command
  line and the printing, and `demo/gen_gpu.bend` its own loop over `gpu.bend`'s model. `utf8_of` (a `String` as UTF-8
  bytes) went from `demo/gen.bend` to `tok.bend`. `forward.bend`, `layer_test.bend` and `sample_test.bend` were
  already callers of `main.bend` (and of `load.bend`) and nothing else, so they did not change.
- **The API.** `tok.bend`: `Tables` (the merge rules and the byte permutation, built once), `load(dir)`,
  `read_tables(merges, perm)`, `encode(tb, text)`, `decode(tb, ids)` and `chat(tb, ms, gen)`, over the byte-level
  `encode_text`, `decode_text` and `chat_ids`, which keep their signatures. `gen.bend`: `Pick` (`Greedy`, `Draw`),
  `choose`, `generate(c, m, pk, chat, ids, n)`, which returns the tokens (the id and logit of each) and hands the
  model back, and `tokens`, the same loop one token at a time. `llama/README.md` lists every name.
- **Tokens one at a time, without a callback.** `demo/gen.bend` prints each token with its time, so the loop cannot
  only return a list. A closure can be called once in Bend, so a callback per token would have to be a template
  (`~f`), which cannot capture the start time or the flags. `tokens` returns a value instead: `Tok{am, cs, m, rest}` is
  one new token, the model, and the rest of the generation, which runs when it is given the model back (`rest(m)`),
  like the next step of a generator; `End{m}` is the end. The caller walks it: `demo/gen.bend` prints a line and asks
  for the rest, `generate` collects (`take`). The loop is the old one, recursing inside `Out.then`'s closure, with its
  two forward calls as they were.
- **A draw's candidates are computed once.** `choose` calls the two halves of `sample`, `topk` and `sample.cs`, and
  hands the candidates out with the token, so `GEN_CANDS=1` prints the list the draw used. Before, the demo called
  `sample` and then `topk` again to print it. The F32 operations and their order are the same, and
  `reference/test_sample.py` finds the same draws.
- **One change in order, none in output.** `read_tables` parses the merges file, checks it and builds the rules in one
  call, so `gen` builds the rules before it loads the weights (it built them after). A malformed table is still
  refused before anything else is read.
- **The entry.** `llama/package.bend` imports the other four files, because `--publish` sends an entry and what it
  imports; BendTorch's entry has the same name. `make laws` runs `bend` and `--verdict` on each of the five files
  (`ALL PROOFS CHECK` from each), fails on an import of `load.bend`, of binary-read or of a file outside `llama/`, and
  fails if the entry misses a file. A package file must not name tensor-gpu or `gpu.bend` even in a comment: the grep
  that guards `main.bend` reads all five.
- **A program on the package alone.** `demo/hello.bend`, 19 lines of code: the tables, the config and the model (with
  `main.bend`'s plain-Bend loader), a prompt encoded, n greedy tokens, the ids printed. `make check` builds it from a
  copy of the five files in `.scratch/pkg`, where an import from outside the package does not compile, and compares its
  128 tokens for "Once upon a time" with `bench/expected-<MODEL>.txt` (`reference/test_hello.py`): the same on the
  135M and on the 360M (about 11 and 22 s on a busy machine). The same from a folder outside the repository that
  holds a copy of the five files, `hello.bend` and nothing else. An absolute path cannot stand in for the copy: Bend
  refuses an import path with a segment that is not a plain name, and this repository's folder is `llama.bend`.
- **No bit moved.** Before the first change I saved the output of 22 `gen` command lines (greedy, sampled, chat,
  `GEN_CANDS=1`, one thread, bad arguments, an empty prompt, a malformed table), 18 of `tok` and 8 of `gen_gpu` with its
  bangs on the CPU threads; after the last change the 48 outputs are byte for byte the same, the times aside. A base
  model never emits `<|im_end|>` in them, so I also ran four chat turns on the 135M's instruct checkpoint: two greedy
  ones and a sampled one stop at `<|im_end|>`, one runs its 64 tokens, each the same before and
  after. The checklist (`docs/release.md`, section 2) on Bend 2.0.40, a busy machine, so no timing here is a
  measurement: `make laws`; `make check` on the 135M (0 failures, the thread probe on 1.00 and 7.21 cores); `make bits`
  on 16 threads and on one (23 outputs identical to the saved bits); `reference/test_gen.py` on the 360M (12 prompts and
  the two malformed tables, 0 failures); `make bench`, `make bench-gpu` and `GPU=off` (transformers' tokens); the
  emitted C still has `par_att`'s two joins (`..._par_att_j0` and `_j3`); `make lint`: 0 findings, 12 suppressed, as
  before (one run of six stopped with the checker's "Maximum call stack size exceeded" on `demo/gen_gpu.bend`, as on
  2026-10-28; run again, it passed). I did not run the 1.7B.
- **Not done.** Nothing is published: `bend-ml-llama@0.2.1.1` on BendHub is still `main.bend` alone, and the READMEs'
  import lines stay as they are until the next version goes out from `llama/package.bend`.
- **Debt: a first law for the tokenizer.** I wanted "the pieces of the pre-tokenizer, joined, are the input bytes". As
  the code stands it is false on the list the pre-tokenizer works on, where every byte carries its class as a tag: the
  piece "space + run" is rebuilt from the space's byte without its tag, so "a b" goes in as `97 800 98` and comes out as
  `97` and `32 98`. It can hold once the tags are taken off (`nats_of`, the next step), but stating it there needs
  `U32.mod(U32.mod(c, 256), 256) == U32.mod(c, 256)`, and the only fact Base proves about U32 arithmetic is
  `U32.add_comm`. Keeping the tagged byte in that piece would make the statement true on the tagged list without
  changing an id; the proof would still need "every piece is non-empty" for the fuel of `split`, over the five kinds of
  piece. Left for a session of its own.

## The prompt's positions without the activations on one band (2026-11-12)

`forward_pre` runs the prompt's positions, whose logits nobody reads. On one band it still kept every layer's
activations, as `forward_gen` did until `a76390e`; it now leaves them empty there too (`layers(False{}, ..)`). The
ids and logit bits do not move: `make check`, `make bits` on 22 threads and on one (23 outputs identical), and the
twelve chat turns, whose prompts are 33 to 52 ids, on the three instruct checkpoints on one thread (0 failures).

- **Measured** in a third idle round (09:57 to 10:08, nobody at the machine), `83e1125` against `961308b`, one thread
  pinned to a performance core: ms from the start of the prompt to the first new token, with 56 prompt ids on the
  135M and the 360M and 25 on the 1.7B, in eight interleaved blocks, the desktop still in five and redrawing every
  frame in three (the notification of the entry on the generated positions), as median and range:

  | model, prompt ids | desktop | kept | left empty | time | instructions |
  |---|---|---|---|---|---|
  | 135M, 56 | still | 3476 (3408-3555) | 3460 (3346-3500) | -0.5% | -2.9% |
  | 135M, 56 | redrawing | 3304 (3269-3312) | 3095 (3041-3100) | -6.3% | |
  | 360M, 56 | still | 9073 (8965-9283) | 9003 (8624-9013) | -0.8% | -1.9% |
  | 360M, 56 | redrawing | 9170 (9151-9186) | 8737 (8631-8809) | -4.7% | |
  | 1.7B, 25 | still | 21648 (20906-21921) | 20918 (20730-21318) | -3.4% | -0.8% |
  | 1.7B, 25 | redrawing | 20369 (20158-20536) | 17929 (17927-17999) | -12.0% | |

  With the desktop still every pair of ranges overlaps; with it redrawing they are apart on the three. The control,
  the 135M on 16 threads, where both programs run the same code: 2666 and 2707 ms, the ranges overlapping.
- So it is the generated positions' picture again: fewer instructions, no time I can measure on a quiet machine,
  5 to 12% on a machine whose desktop is at work, and never slower. I claim no number for the quiet machine.
- **It is not the panel.** The entry on the generated positions says "the screen changing". In this round the panel
  was off, the display driver raised no interrupt in any run (about 11,400 a block in the round before), and the same
  notification had the same effect: the 1.7B's program with the activations empty took 87 G cycles with the desktop
  redrawing and 102 to 104 G with it still, for the same instructions. What makes the difference is the desktop's
  processes, the compositor and the notification server, at work on other cores for every frame, with the panel on
  or off. I still do not know what in the processor it changes.
- Raw rows: [`bench/2026-11-12-activations/prompt.tsv`](bench/2026-11-12-activations/prompt.tsv).

## The prompt in one pass (2026-11-12)

Until now a prompt ran one position at a time (`forward_pre`), and every position read every weight matrix: a chat
turn of 37 ids spent most of its time there. `llama/prompt.bend`, a new file of the package, runs the prompt's
positions through each layer together.

- **How.** `forward_prompt` puts the embedding rows of the n ids in an array, one row a position, and every layer
  runs `block_p` on it: the norm of every row; Q, K and V by three products; then position by position, as
  `block_gen` does, the rotations, the push into the cache and attention; the output projection by a product; the
  residual and the second norm; gate and up by two products, SwiGLU row by row, down by a product; the residual. The
  final norm and the product by the embedding run on the last position only. Between the products each position is
  read back as a list and goes through `main.bend`'s own functions, so every number is computed by the same
  operations in the same order.
- **The product.** One band of W and the n rows of X go to tensor-array's `gemm_t8` (cells of 8) with W as its
  first operand, so each row of W meets every position before the next row is read. I had planned the operands the
  other way round (`Mat.matmul_nt`'s layout), which walks the packed W once per position: on a probe of the 1.7B's
  8192 x 2048 with 25 positions, on one thread, 121 ms against 45, and 201 ms row by row, the old path's order (a
  diagnosis, not an idle run). The layouts give the same bits: a product of two numbers commutes exactly, and the
  sums along a row are the dot product's in all of them (tensor-array's `tests/t8.bend` checks cells of 8 against the
  scalar loop). The bands run as `Bands.matvec_l` runs them for one vector: the two halves in a parallel let, each
  with a copy of X.
- **The cache's index stays static.** A layer's position loop holds the cache at `KV<cap, t>` with `left` positions
  to go and an erased proof that t + left = tT, where tT <= cap. Each push gets its proof of room from `step_room` and
  `leb_trans`, and at the end `add_zero` turns t + 0 = tT into t = tT; `kv_cast` asks for that proof and rebuilds the
  cache at tT (the count is in the type only, as in `KV.push`). `bend --verdict` accepts the file; it holds no law of
  its own yet.
- **`gen.bend`'s `tokens`** runs a prompt of two ids or more through `forward_prompt`, chooses the first token from
  its logits and continues its loop at the prompt's length. One id keeps the old path (`tokens.seq`), which
  `GEN_SEQ=1` selects in `demo/gen.bend` for any prompt.
- **The same bits.** `reference/test_prompt.py` (new, in `make check`) runs the two paths of one program on prompts
  of 1, 2, 7 and 77 ids and on a chat turn, on one thread and on 16: the same prompt ids, generated ids, logit bits
  and text, on the three models and on the 135M's instruct checkpoint. The checklist on a busy machine: `make check`
  (10 tests, 0 failures, the laws with `--verdict` on the package's six files among them), `make bits` on 22, 1, 2
  and 4 threads (23 outputs identical), `reference/test_gen.py` on the 360M and on the 1.7B, the twelve chat turns on
  the three instruct checkpoints on 1 and 22 threads, bend-lint with 0 findings.
- **Measured** in an idle round (12:42 to 13:05, nobody at the machine), `250bc14` against `4770462`: ms from the
  start of the prompt to the first new token, medians of 5 alternated rounds (3 for the 1.7B), every pair of ranges
  far apart:

  | model, prompt ids | 1 thread, before → now | 16 threads, before → now | now, its best count |
  |---|---|---|---|
  | 135M, 56 | 3510 → 1115 (3.1x) | 2714 → 1034 (2.6x) | 775 on 4 threads |
  | 135M, 77 | 4727 → 1537 (3.1x) | 3858 → 1409 (2.7x) | 1042 on 4 |
  | 360M, 56 | 9169 → 2905 (3.2x) | 5105 → 1788 (2.9x) | 1593 on 4 |
  | 360M, 77 | 12663 → 3936 (3.2x) | 7201 → 2504 (2.9x) | 2144 on 4 |
  | 1.7B, 25 | 21101 → 6794 (3.1x) | 6266 → 2406 (2.6x) | 2404 on 22 |
  | 1.7B, 77 | 65388 → 17960 (3.6x) | 20829 → 7281 (2.9x) | 6912 on 8 |

  A prompt position costs 20 ms on the 135M on one thread (63 before), 51 on the 360M (164) and 233 to 272 on the
  1.7B (845); on one thread the whole run takes 35.1 G instructions instead of 78.0 G (the 135M, 56 ids).
- **What it does not do yet.** The pass gains little from threads on the two small models: both are fastest on 4
  threads and slower from 8 on. Products are about half of one thread's time (a diagnosis profile of the 135M:
  `gemm_t8` 46%, packing the operands 5%); the list work between them runs on one thread, and with 16 bands each
  product copies the prompt's rows at every fork and packs them again in every band. A layer's products that do not
  depend on each other (Q, K and V; gate and up) still run one after another.
- **The tokens after the prompt** are the code they were. On 16 threads they came out faster in this round after
  the one-pass prompt (47.0 against 62.9 ms on the 135M, over the first eight tokens), which is a transient of the
  machine and not of the program: in a diagnosis after the round, 64 tokens after the same prompt cost 46, 53, 60
  and 64 ms over tokens 1-8, 9-16, 17-32 and 33-64 after the one-pass prompt (1.0 s of 16 threads before them) and 61,
  62, 64 and 65 ms after the position-by-position one (2.7 s before them). The first seconds of a 16-thread run are
  faster than its steady state, by about a quarter on the 135M; I take it for the processor's power budget and did
  not check. The 32-token rows of `BENCHMARK.md`'s tables are inside that window, for every system alike.
- Raw rows: [`bench/2026-11-12-prompt-pass/`](bench/2026-11-12-prompt-pass/).

## A conversation that keeps its caches (2026-11-12)

`gen --chat` answered one user turn, and a second turn would have meant running the whole conversation again. Now
the caches stay between the turns.

- **In the package.** `llama/gen.bend` has `Chat<c, cap>`, a conversation between two answers (the positions in the
  caches and the last answer's last token, when it has not run yet), and `turn`, which gives the next answer one
  token at a time as `tokens` does. The turn's ids go through `prompt.bend`'s pass at the positions after the ones
  already there, the last position's logits choose the first token, and the loop goes on from it; `Over` hands the
  conversation back with why the answer ended. `llama/tok.bend` has `chat_next`, the ids that follow an answer in
  the template: `<|im_end|>`, a newline, the user's turn and the assistant's opening.
- **The room.** The caches have room for `cap` positions, fixed when the conversation starts. `fit` counts a
  turn's k ids against the positions left and returns the rest with the equation k + rest = room, or `Short`. From
  that equation and the conversation's own t + room = cap, `room_inv` and `room_le` give the two proofs
  `forward_prompt` asks for. A turn that does not fit has no proof to offer, so it cannot be written into the
  caches: it answers `Unfit` and the conversation comes back as it was. When the room ends inside an answer, the
  answer stops there (`Full`). The conversation does not carry its t + room = cap between the turns, because an
  erased proof cannot be a field of a value: each turn counts t against cap again (`fit(t, cap)`), and that is the
  equation it runs on. No new law: these are lemmas, and `kv_room` still says why a push inside the room does not
  wrap. `bend --verdict` accepts the file.
- **What a conversation keeps is ids.** When an answer ends, its last token has not gone through the model (the
  loop stops before it). The next turn runs it first, unless it is a stop token: an `<|im_end|>` is then the
  template's own, and an end-of-text token is left out, as `transformers` leaves it out of the answer's text. A
  draw's index counts from the answer's first token. So an answer is, bit for bit, what `tokens` gives for the ids of
  the whole conversation up to it, greedy or sampled.
- **Against `transformers`.** `reference/chat_turns_ref.py` generates three conversations of three turns, every
  turn from the whole conversation in ids, and records for each turn whether those ids are `apply_chat_template`'s
  for the messages and the answers' texts. They are in the 27 turns of the three instruct checkpoints. On the 135M
  base they are in 8 of 9: a base model continues the template's text, and one of its continuations does not encode
  back to its ids. `reference/test_chat_turns.py` (new, in `make check`) runs the conversations on one thread and on
  16: at every turn the ids the program has run are the reference's conversation, the answer's ids and text are
  identical, and the chosen logits are within 1.3e-6 on the 135M-Instruct, 1.4e-6 on the 360M-Instruct and
  1.4e-6 on the 1.7B-Instruct, and the two thread counts print the same logit bits. In the same binary, every
  turn again as one prompt of the whole conversation, run from nothing, gives those ids and logit bits too; so does
  a sampled conversation (temperature 1.5, which leaves the greedy answers) against one prompt with the same seed.
- **The room, tested.** With room for the first turn and three positions more, the first answer is cut after four
  tokens, the same four, the program says the caches are full, and the next turns answer `unfit` with the positions
  they would need. With room for eight positions no turn runs, and each one is offered again as the conversation's
  first.
- **`demo/gen.bend --chat -`** reads a turn a line from the standard input and writes the answer's text as its
  tokens come; a piece that ends in an unfinished UTF-8 sequence waits for the token that completes it. What
  `IO.write` writes reaches a terminal only when the runtime next waits, so each piece is followed by
  `IO.sleep(0)`. `GEN_TRACE=1` prints the lines the tests read, `GEN_CTX` sets the room (2048 positions by default)
  and `GEN_IDS=1` reads a prompt as ids, which is how the tests run a whole conversation as one prompt.
- **Time**, in an idle round (18:57 to 19:11, nobody at the machine), at `e0c785d`: ms from a turn's line to the
  first token of its answer, with the caches kept → with the conversation so far run again as one prompt; medians of
  5 alternated rounds (3 for the 1.7B). The first conversation's turns have 37, 15 and 19 ids of their own and the
  third's 52, 17 and 13; a later turn's prompt is the whole conversation, 59 and 85 ids, 93 and 130.

  | model, threads | conversation 1: turn 2 | turn 3 | conversation 3: turn 2 | turn 3 |
  |---|---|---|---|---|
  | 135M-Instruct, 1 | 389 → 1169 | 487 → 1674 | 466 → 1836 | 391 → 2602 |
  | 135M-Instruct, 16 | 318 → 777 | 407 → 1087 | 390 → 1203 | 331 → 1743 |
  | 360M-Instruct, 1 | 1005 → 3004 | 1223 → 4273 | 1186 → 4654 | 1012 → 6500 |
  | 360M-Instruct, 16 | 561 → 1579 | 739 → 2281 | 712 → 2481 | 624 → 3507 |
  | 1.7B-Instruct, 16 | 1909 → 4763 | 2461 → 7224 | | |

  A later turn answers 2.4 to 6.7 times sooner with the caches kept, every pair of ranges far apart. A first turn
  has nothing to keep, and it came 49 to 104 ms later than the same ids as one prompt: the conversation's clock
  starts before the turn's text is encoded, and the one-prompt runs were given their ids. Timed alone afterwards (a
  diagnosis), the tokenizer takes 53 and 89 ms for these two first turns and 16 to 21 ms for a later one, so the
  later turns' numbers carry that much encoding too. Raw rows:
  [`bench/2026-11-12-chat-turns/`](bench/2026-11-12-chat-turns/).
- **Checks** on a busy machine: `make check` on the 135M and on the 135M-Instruct (11 tests, 0 failures each, the
  laws with `--verdict` on the package's six files among them), `make bits` on 22 threads and on one (23 outputs
  identical), `test_chat_turns.py` on the 360M-Instruct and on the 1.7B-Instruct, bend-lint with 0 findings.
- **Not done.** Nothing is dropped from a conversation's start to make room: it ends when the caches are full. A
  system message of one's own is not in `gen`. The package has no call that returns a whole answer at once, as
  `generate` does for a prompt: a caller walks `Turn`, as `demo/gen.bend`'s `say` does.

## The pass's heads in sequence (2026-11-12)

The prompt's pass gained little from threads on the two small models and lost time from 8 threads on (two entries
above). The products were not the reason.

- **What pointed away from the products.** With the model in two bands whatever the thread count, the 135M's 56-id
  prompt took 841, 904, 1012, 1090 and 1125 ms on 2, 4, 8, 16 and 22 threads (a diagnosis on a busy machine): the
  same two tasks, slower with every thread added. And the process's system time grew with the threads, from 0.09 s
  on one to 2.2 s on 16.
- **Why.** `block_p` passed the model's band depth to `attention`, so every position's key/value heads ran in a
  parallel let: a few microseconds of work each, 1,680 times for 56 positions and 30 layers, in the stretch between
  two products, which runs on one thread. For a parallel let the runtime wakes every worker thread; each finds
  nothing left to do, yields a while and sleeps again. That is processor time on the other cores and wall time
  for the one thread that works. Generation has the same fork right after its products' own, and there I could not
  measure a cost: 64 tokens within 3% with the heads in sequence or in parallel, on 4 to 22 threads (a diagnosis).
- **The change.** In the pass `attention` runs at depth 0, a position's heads one after another, whatever the
  model's depth; `atts`, `block_p` and `run_p` lose their depth parameter. Generation is untouched. The commit before
  it makes a fork of the band product clone the positions once instead of twice (15 copies for 16 bands instead of
  31), which I could only see on the 135M (a diagnosis: 734 to 675 ms on 8 threads).
- **The same bits.** Each head is computed the same way in both orders. `reference/test_prompt.py` compares the pass
  with the position-by-position path, whose heads still run in parallel on 16 threads: the same ids, logit bits and
  text. The checklist on a busy machine: `make check` on the 135M and on the 135M-Instruct (11 tests, 0 failures
  each), `make bits` on 22 threads and on one (23 outputs identical), `test_gen.py` and `test_prompt.py` on the 360M
  and on the 1.7B, `test_chat_gen.py` and `test_chat_turns.py` on the 360M-Instruct and on the 1.7B-Instruct.
- **Measured** in an idle round (18:42 to 18:56, nobody at the machine), the two commits together, `e0c785d` against
  `6211b24`: ms from the start of the prompt to the first new token, before → now, medians of 5 alternated rounds (3
  for the 1.7B, which ran on 8 threads and more).

  | model, prompt ids | 1 thread | 4 | 8 | 16 | 22 |
  |---|---|---|---|---|---|
  | 135M, 56 | 1116 → 1108 | 783 → 655 | 872 → 711 | 1036 → 721 | 1052 → 657 |
  | 135M, 77 | 1531 → 1515 | 1066 → 904 | 1184 → 966 | 1408 → 977 | 1419 → 925 |
  | 360M, 56 | 2893 → 2886 | 1619 → 1443 | 1653 → 1538 | 1784 → 1474 | 1879 → 1391 |
  | 360M, 77 | 3930 → 3881 | 2160 → 1994 | 2269 → 2070 | 2532 → 2038 | 2659 → 1989 |
  | 1.7B, 25 | | | 2403 → 2340 | 2411 → 2261 | 2314 → 2246 |
  | 1.7B, 77 | | | 6865 → 6538 | 7131 → 6387 | 7198 → 6325 |

  On one thread nothing changes: three of the four pairs of ranges overlap, and the 135M's 56 ids take 35.11 and
  35.09 G instructions. On more threads every pair of ranges is apart: the 135M's pass is 15% to 38% faster on 4 to
  22 threads, the 360M's 7% to 26%, the 1.7B's 3% to 12% on 8 to 22. The process that loads the 135M and runs the 56
  ids and one token spent 2.20 s in the kernel on 16 threads and spends 0.37 s now, with 89,740 and 20,709 voluntary
  context switches (22 threads: 3.38 and 0.48 s, 128,303 and 22,094; one thread: 0.09 s and about 830 either way).
- **What is left.** The small models no longer lose time past 4 threads, and they gain none: the 135M's 56 ids take
  655, 711, 721 and 657 ms on 4, 8, 16 and 22. What runs between the products is about half of one thread's time
  and stays on one thread, and a layer's independent products (Q, K and V; gate and up) still run one after
  another. The first tokens after the prompt, which are no control on many threads (two entries above), came out
  between 8.1% faster and 1.8% slower after the change on 4 threads and more, faster in 19 of the 22 cases; I did
  not look into it.
- Raw rows: [`bench/2026-11-12-prompt-threads/`](bench/2026-11-12-prompt-threads/).

## A small parallel let, measured and reported upstream (2026-11-12)

The fork that slowed the pass (the entry above) is not llama.bend's own: any small parallel let between sequential
code pays for it. I cut it to a program of 25 lines, [`docs/upstream/fork_wake.bend`](docs/upstream/fork_wake.bend)
(2,000 rounds of 44 µs of sequential code and then two leaves of under a microsecond, in a parallel let or one after
the other), and reported it as [bendlang/bend#2141](https://github.com/bendlang/bend/issues/2141).

- **Measured** in two idle rounds (18:42 to 19:17 and 20:40 to 20:52), Bend 2.0.40, medians of 5 runs; upstream's
  main at `f3115277` gives the same within the ranges.
  - On 16 threads the program takes 154 ms with its leaves in a parallel let and 92 ms with them in sequence, with
    1.17 s of system time and 50,858 voluntary context switches against none and one. On one thread the two take
    the same time.
  - The system time is the worker threads' yields. Counted with an `LD_PRELOAD` shim, a parallel let is two turns
    of the runtime's pool; each wakes every worker, and a worker with nothing to run calls `sched_yield` 128 times
    before it sleeps again: 128 calls a let on 2 threads, 384 on 4, 1,863 on 16. With another count in the emitted C
    the system time changes and the wall time does not.
  - A let has a floor in wall time whatever is around it: 21 µs on 16 threads with the lets back to back, 8 µs on
    4 threads, 3 µs on 2.
  - The code after a let runs slower. It goes on in whichever thread took it: on 16 threads the main thread runs
    15% of the program's own code, and 27% of it runs on efficiency cores. With 422 µs of sequential code between
    the lets, the program is 38% slower than its sequential twin on 16 threads, and 22% slower when kept on the
    performance cores.
- **What it means here.** A parallel let pays when its halves are far above those costs. The products' forks are:
  a band of the 135M's products takes about 150 µs (a diagnosis). Attention's heads over a prompt's short cache
  are not, so the pass runs them in sequence; generation keeps them in parallel, where I could not measure the
  difference. It also fits what the thread counts show for a token: its 211 products each pay a let's floor, which
  grows with the threads, and the list work between them runs slower on many threads than on one. The next entry
  measures the part of that a command can remove.

## Threads on the performance cores (2026-11-12)

The code after a fork goes on in whichever thread took it, so on a processor with two kinds of cores a part of a
token's sequential work can land on the slow ones. Keeping the process on the fast ones is one command (`taskset`),
so I measured it.

- **Measured** in the second idle round (20:46 to 20:52, nobody at the machine), `e0c785d`, a 56-id prompt and 33
  new tokens: ms a token after the first, and ms to the first token, medians of 5 alternated rounds. My machine has
  six performance cores with two threads each (CPUs 0-11), eight efficiency cores (12-19) and two low-power ones.

  | CPUs, threads | 135M: a token | first token | 360M: a token | first token |
  |---|---|---|---|---|
  | any, 4 | 44.4 | 648 | 91.8 | 1478 |
  | any, 8 | 45.8 | 720 | 89.6 | 1536 |
  | any, 12 | 53.0 | 692 | 95.7 | 1353 |
  | any, 16 | 54.9 | 725 | 100.3 | 1492 |
  | any, 22 | 57.9 | 673 | 109.0 | 1412 |
  | four performance cores (`taskset -c 0,2,4,6`), 4 | 44.2 | 655 | 86.6 | 1447 |
  | the six of them (`taskset -c 0,2,4,6,8,10`), 6 | 46.2 | 637 | 92.0 | 1425 |
  | their twelve threads (`taskset -c 0-11`), 8 | 42.7 | 641 | 81.9 | 1429 |
  | their twelve threads, 12 | 48.7 | 665 | 90.0 | 1436 |

- **A token.** 8 threads on the performance cores' twelve are the fastest on both models: 42.7 ms against 45.8 for
  8 threads left to the system on the 135M (the ranges apart: 42.6 to 43.0 and 45.5 to 46.4), and 81.9 against 89.6
  on the 360M (81.6 to 82.1 and 89.0 to 90.3): 7% and 9% less, and 26% and 25% less than the 22 threads the runtime
  takes when nothing is asked.
- **The first token** gains less, and not everywhere: 641 against 720 ms for 8 threads on the 135M, where 4 threads
  left to the system take 648; on the 360M, 12 threads left to the system are the fastest (1353 ms).
- **One machine.** Which CPUs are the fast ones is the machine's (`lscpu -e` lists them), and I have not measured
  another processor. Nothing in the program changes: each model's 45 runs give the same ids and logit bits.
- Raw rows: [`bench/2026-11-12-performance-cores/`](bench/2026-11-12-performance-cores/).

## v1.6.0 and bend-ml-llama 0.3.0.0 (2026-11-12)

- **What it holds**, since v1.5.2 (the entries above, all of 2026-11-12): generation and the prompt's positions
  without the activations on one band; the band depth by thread count and width; the three instruct checkpoints;
  the tokenizer, the chat template and the generation loop as files of the package; the prompt in one pass; a
  conversation that keeps its caches; the pass's heads in sequence; and the README and `BENCHMARK.md` measured again
  on an idle machine.
- **A minor** by bend-ml's `docs/VERSIONING.md`: a conversation, the prompt in one pass and the instruct checkpoints
  are new capabilities.
- **Published `bend-ml-llama@0.3.0.0`**, hash `0xf3d14d7bad8726b73c5072bce72b710c`, from `llama/package.bend`: 8 files,
  178,694 bytes (the entry, `main.bend`, `unicode.bend`, `tok.bend`, `prompt.bend`, `gen.bend`, the `LICENSE` and the
  README). Up to 0.2.1.1 the package was `main.bend` alone. The third number would have been enough for new API; I
  moved the second because the package changes what it is for (from the model to a prompt's tokens) and one helper
  of `main.bend` changed its signature (`depth_sel`; `depth_in` is new). The rest of `main.bend`'s signatures are
  0.2.1.1's, with two changes in what they do: generation and the prompt's positions leave the activations empty on
  any band depth, and the loader's depth follows the thread count and the model's width.
- **Checked from a folder outside the repository**, with nothing in it but the two programs: `demo/hello.bend` with
  its three imports pointed at `bend-ml-llama@0.3.0.0/` prints `transformers`' 128 tokens for "Once upon a time" on
  the 135M (`reference/test_hello.py`, 0 failures); `demo/forward.bend` on the published `main.bend` with its own
  plain-Bend loader passes `reference/test_forward.py` on the 135M (11 prompts, 0 failures, logits within 1.04e-5 of
  `transformers`, the same argmax) and prints, byte for byte, what the repository's `forward` prints with
  `load.bend` (7,372,549 bytes on `fwd0`'s ids). The READMEs import 0.3.0.0.
- **The checklist** (`docs/release.md`, section 2) on `fd413a4`, whose code is the release's, Bend 2.0.40, a busy
  machine: `make laws` (`ALL PROOFS CHECK` from bend and from `--verdict` on the package's six files, both bad
  programs rejected with their own error); `make check` on the 135M and on the 135M-Instruct (11 tests, 0 failures
  each; the thread probe on 1.00 and 6.95 cores); `make bits` on 22 threads and on one (23 outputs identical);
  `test_gen.py` and `test_prompt.py` on the 360M and on the 1.7B; `test_chat_gen.py` and `test_chat_turns.py` on the
  360M-Instruct and on the 1.7B-Instruct; the emitted C has `par_att`'s two joins (`..._par_att_j0` and `_j3`).
  bend-lint 0.2.2: 0 findings, 14 suppressed.

## 2026-11-25: running without Python (L7, first step)

- **What.** `prepared/` holds the files `reference/prep.py` writes that the Bend programs read besides the weights:
  the tokenizer tables `merges_num.txt` and `perm.txt` (443 KB and 1 KB, the same for the six models, which share one
  `tokenizer.json`) and, per model, `cfg.txt` and `w/st.txt` (3 KB). `ids.txt` stays out: only the Python tests read
  it. They carry SmolLM2's Apache-2.0 licence. `scripts/fetch.sh` (`make fetch`) copies them into `data/<MODEL>/` and
  downloads `model.safetensors` at the revision `reference/models.py` pins, checked by the SHA256 the Hub lists for it
  at that revision (the six checked against the Hub's API on 2026-11-25, and against the local downloads).
  `scripts/setup.sh --bend-only` (`make setup-bend`) installs Bend alone. Running a model now takes Bend and 270 MB for
  the 135M, against 1.6 GB with the venv.
- **Gates.** `make check` compares the four files with what `prep.py` writes for the model it checks, so `prepared/`
  cannot drift. A CI job, `no-python`, puts a `python` and a `python3` that fail on the PATH, then runs `make setup-bend
  fetch bench` to "ok". Locally, in a copy of the tree with no venv: `make bench` gives the 128 tokens of
  transformers (`ok`), and `--chat` on the 135M-Instruct answers "The capital of France is Paris."
- **Left (second step).** The preparation itself in Bend: `config.json`, `tokenizer.json` and the safetensors header
  are JSON, so a JSON reader first (one on BendHub if there is one, else a package of ours), then the question upstream.

## 2026-12-19: the preparation in Bend (L7, second step, on a local branch)

- **What.** `demo/prep.bend` writes `reference/prep.py`'s four files from a model's `hf/` folder with no Python:
  `cfg.txt` (with `cfg_line`'s checks, which it prints and then leaves `cfg.txt` out), `st.txt` (each tensor's dtype,
  shape and length checked against the config, then its offset), `perm.txt` and `merges_num.txt` (GPT-2's
  bytes_to_unicode, the vocabulary into a Base `Map` in one walk, the merges' symbol table). The JSON is read by
  bend-ml-json, a reader I wrote for this in bend-ml (local there too), imported from a sibling bend2-ml checkout until
  it is on BendHub. Its F32 reader rounds `rms_norm_eps` and `rope_theta` exactly (one IEEE operation; off that path
  it refuses instead of guessing).
- **Gates.** `make check-prep` (`prep-bend`, then `cmp` against `prep.py`'s files): the four files are the same on all
  six models. A config with a bias, `gelu`, an untied head and a 17-digit epsilon gets those four errors and no
  `cfg.txt`. One thread, busy machine: 0.36 s and 79 MB for the 135M.
- **Then, the same day.** bend-ml-json is on BendHub (`bend-ml-json@0.1.0.0`, bend-ml's v1.13.0) and `prep.bend`
  imports it from there. `scripts/fetch.sh` also downloads `config.json` and `tokenizer.json` at the pinned revision,
  each checked by its SHA256 (2 MB more), and the `no-python` CI job runs `make check-prep` after `make bench`: the
  Bend prep must write `prepared/`'s four files again, with Python hidden. `prepared/` stays, so `make bench` does not
  wait on a build of the prep.

## 2026-12-20: the release workflow reports a failing checker (issue #21)

- **What.** `.github/workflows/bend-release.yml` had failed every day since Bend 2.0.41 came out (2026-12-10) without
  opening its issue. Its step runs under `-e` and pipefail, so the checker rejecting `llama/main.bend` on 2.0.41
  (bendlang/bend#2420, `gqa_head`) ended the job before the issue step. Now each command's failure goes into the issue
  (the checker's first lines, the bench's last ones).
- **Check.** Run by hand on `devel`: it opened #21 with the checker's error, the two rejected programs that no longer
  fail for their own reason and the bench's build error, all `gqa_head`'s. The scheduled run reads `main`, so it
  takes this with the next release.

## 2026-12-20: L10's probe, first step: how much a token spends outside the products

- **Question.** L10 (the vectors as arrays) can only save what a token spends outside the matrix products. Before
  writing the array path, I measured that part.
- **How.** Two throwaway builds of `demo/gen.bend` (not committed): `mv` returns a list of r constants instead of the
  product (the rest runs as before; the end-of-text stop is off so the run reaches its count), first with the head's
  product kept, then without it too. 64 tokens after "Once upon a time", the program's own clock, two runs each,
  alternated. **Busy machine** (load 1.5-3.7), Bend 2.0.40: the numbers are for the decision, not for the README.

  | ms a token, 135M | 1 thread | 4 threads | 16 threads |
  |---|---|---|---|
  | as it is | 67.7 | 49.0 | 59.1 |
  | the layers' products left out | 22.5 | 21.6 | 23.3 |
  | every product left out | 10.3 | 14.1 | 18.6 |

- **Reading.** Outside the products a token spends 10 ms on one thread (15%), and that part gets slower with threads:
  14 ms on 4 and 19 ms on 16, 31% of the 16-thread token. So L10's ceiling is about 15% on one thread and about 30% on
  16. The plan's estimate (15-25%) stands; the stop rule (under 10% on 16 threads) needs the array path to remove at
  least a third of that part.
- **And the products.** One thread spends 79% of its samples in `gemm` (perf, 128 tokens). The products take about
  57 ms on one thread and still about 35-40 ms on 4 and 16: they scale less than 2x, and 16 threads are slower than
  4 (59 against 49 ms). That floor is not L10's; it is the next question (the 7 parallel products a layer, 211 joins
  a token, each with its clones of x, or the memory). The 1.7B scales 3x (BENCHMARK.md), so it hits the small models.
- **Next.** The array path of one layer (RMSNorm, RoPE, SwiGLU, the residual and the products' output as arrays,
  attention's input and output converted at its edge first), timed inside `demo/gen` against this baseline, then on an
  idle machine.

## 2026-12-20: L10's probe, second step: the layer's vectors in arrays

- **What.** `block_gen` (generation's layer; `block`, which keeps the activations for the tests, is unchanged) with
  its vectors in arrays: the input converted once, RMSNorm (squares, then `pair_sums` repeated in place, the same
  order as `tree_sum`), the products with x as an array and each band's output kept in its own array, copied once into
  the result instead of read back to a list and joined by `List.append` at every level, SwiGLU and both residuals as
  tail loops, and the output converted back at the end. Attention keeps its lists for now: q, k and v go to lists
  before RoPE, and attention's output comes back to an array. Plain Bend, no `@unsafe`: `bend` and `--verdict` pass on
  the package with it. Local branch `l10-arrays` (one commit).
- **Bits.** The same ids and logit bits as `devel` over 64 tokens on the 135M (4 threads) and over 32 on the 360M and
  the 1.7B (16 threads); the 135M's 128 tokens are transformers'.
- **Time.** Busy machine (load 1.6-2.1), 64 tokens on the 135M, three alternated runs each, ms a token:

  | 135M | 1 thread | 4 threads | 16 threads |
  |---|---|---|---|
  | `devel` | 67.7 | 49.6 | 58.9 |
  | arrays | 62.7 | 30.9 | 35.0 |

  -7% on one thread, -38% on 4 and -41% on 16. One run each at 16 threads, 32 tokens: the 360M 100.2 → 58.8 ms, the
  1.7B 278.4 → 189.0 ms.
- **Reading.** More than the first step's ceiling (19 ms outside the products on 16 threads, 24 ms saved), because
  the joins of the products' lists were counted in the products there: on 16 bands each output was appended four times
  over. The stop rule (under 10% on 16 threads) is far behind. 16 threads are still slower than 4 on the 135M.
- **Left.** The idle-machine numbers before any of this goes into the README; RoPE and attention's input in arrays;
  the head's product and the argmax on an array; then whether it goes into the package as `block_gen` (it needs no
  exception to the proof rules) or stays a lane beside it.

## 2026-12-20: L10, the layer in arrays, on devel

- **Then, the same night.** RoPE in place on the q and k arrays (rot_lo's and rot_hi's expressions), attention's heads
  read once from the rotated arrays (attention only joins a head's two halves, so a head goes as `Head{Nil, head}`),
  and `head_of`'s product (the embedding, 49,152 rows) into an array read back once. The same bits.
- **Busy machine**, 135M, 64 tokens, three alternated runs, ms a token: `devel` before 67.6 / 48.3 / 58.4 on 1 / 4 /
  16 threads, the first step 62.5 / 30.3 / 34.4, this one 61.2 / 26.3 / 29.3: -9%, -46% and -50%.
- **Checklist** (`docs/release.md`, section 2) on this code: `make laws` (`ALL PROOFS CHECK` and `--verdict` on the
  six files, both bad programs rejected), `make check` on the 135M (0 failures), `make bits` identical on 16 threads
  and on one, `test_gen.py` on the 360M and the 1.7B and `test_chat_gen.py`, `test_chat_turns.py` on the
  135M-Instruct (0 failures), `par_att`'s two joins in the emitted C. `GPU=off make bench`: transformers' tokens.
  `forward`, `hello`, `layer_test`, `sample_test` and `gen_gpu` build.
- **Merged into devel** (the two commits of `l10-arrays`). `block`, which keeps the activations for the tests, and
  the prompt's pass (`prompt.bend`) still use lists. The package changed, so the next release bumps
  `bend-ml-llama`; the README and BENCHMARK keep their numbers until the idle round.

## 2026-12-20: bend-ml-llama 0.3.1.0 on BendHub

- Published from `llama/` (`bend package.bend --publish bend-ml-llama@0.3.1.0`, 8 files, 190,417 bytes,
  `0x416b2bfcb6bd16cfa80f73aac34dd6c2`): the layer in arrays above, the same API and bits as 0.3.0.0. Checked from a
  folder outside the repository: `demo/hello.bend` with its three imports at `bend-ml-llama@0.3.1.0/` prints
  transformers' 128 tokens. The READMEs point at it.

## 2026-12-20: v1.7.0

- PR #22, CI green, merged as afc0f15, tag `v1.7.0`, GitHub release: the layer in arrays with `bend-ml-llama@0.3.1.0`,
  running without Python, and the release watch's issue. The README and BENCHMARK keep their numbers until the idle
  round.
- **Band depth, after the arrays.** Busy machine (load up to 4), `depth_in` forced to 2, 3 and 4 (4, 8 and 16 bands)
  at 4, 8 and 16 threads, 48 tokens, two runs: on the 135M every depth is within 26.8-28.6 ms at 4 threads and the
  rule's own choice is within noise of the best at 8 and 16 (16 threads with 16 bands: 28.6 ms, 4 threads with 4:
  27.7); on the 360M the rule's choice is the best at 16 threads (55-61 ms against 77-108 with fewer bands). The rule
  stays; the gap between 4 and 16 threads is mostly gone with the lists.

## 2026-12-20: the prompt's pass on arrays

- **What.** `prompt.bend` read each product's band results back as one list per position (`vec`), and ran RMSNorm,
  the residual sums, SwiGLU and RoPE on lists, writing each row back. Now each product's results are turned into a
  row-major array once (`rows`), the residual sums and SwiGLU run over the whole array, RMSNorm and RoPE row by row by
  offset with `block_gen`'s array loops, and attention reads each position's heads from the rows. Profile before
  (one thread, 64-token prompt): `gemm_t8` 39%, `term_drop` (lists freed) 20%.
- **Bits.** The same ids and logit bits over 16 tokens after a 64-token prompt.
- **Time to the first token**, busy machine, the 135M, that prompt, three alternated runs (the program's own clock):
  1.82 → 1.19 s on one thread, 1.24 → 0.61 s on 4, 1.30 → 0.58 s on 16.
- **Checklist** (`docs/release.md` section 2) on this code: `make laws`, `make check` on the 135M, `make bits` on 16
  threads and on one, `test_prompt.py`, `test_gen.py` on the 360M and the 1.7B, `test_chat_gen.py` and
  `test_chat_turns.py` on the 135M-Instruct: 0 failures; `par_att`'s two joins in the emitted C.

## 2026-12-20: bend-ml-llama 0.3.2.0 on BendHub

- Published from `llama/` (`0xb92d36166eaa002a503e7dd4100c6188`): the prompt's pass on arrays, the same API and bits
  as 0.3.1.0. `demo/hello.bend` on the published package, from a folder outside the repository: transformers' 128
  tokens. `GPU=off make bench`: transformers' tokens.

## 2026-12-20: v1.7.1

- PR #23, CI green, merged as 69ce078, tag `v1.7.1`, GitHub release: the prompt's pass on arrays with
  `bend-ml-llama@0.3.2.0`.

## 2026-12-20: L8, Llama 3.2 1B, first step: the model, token for token

- **Weights.** From the open mirror `unsloth/Llama-3.2-1B` at `9535bd9b` (`meta-llama/Llama-3.2-1B` is gated; my
  choice). `model.safetensors` 2,471,645,608 bytes, SHA256 `68a2e4be…6809a`; `tokenizer.json` `6b9e4e7f…537b`;
  `config.json` `8f028e2c…78dd`, which carries the mirror's `unsloth_fixed` and a `pad_token_id` (128004). I could
  not compare it with Meta's without a token. The tests below run transformers on this same config, so they check
  Bend against it, not the config against Meta's.
- **Config and laws.** `llama32_1b()`: 8 key/value heads of 4 query heads, heads of 64, feed-forward 8192, 16 layers,
  vocabulary 128,256. `llama32_1b_sizes` (hidden 2048, 32 heads, keys of 512) and `layout_llama32_1b` (1,235,814,400
  values, the checkpoint's count) check. The README's claim holds so far: the layers are SmolLM2's code, and only the
  config changed, plus two things the config now carries:
  - **RoPE's `llama3` scaling** (`RS`: `Plain{}` or `L3{factor, low, high, orig}`), transformers'
    `_compute_llama3_parameters` in its F32 order, with 2π rounded to F32 as torch does. `inv_freq` is bit for bit the
    model's buffer (0 of 32 differ).
  - **The end-of-text id** (`Cfg.eos`): generation stopped at id 0, SmolLM2's `<|endoftext|>`, which on Llama 3 is
    `!`. It stops at the config's id now (128001 for the 1B).
  - `cfg.txt` gets the four scaling numbers and the id only when a model has them, so SmolLM2's files are unchanged.
- **Tests.** The layer test on layers 0 and 15 and a 40-position case: every intermediate within tolerance (the
  reference took layer 15's output from `hidden_states`, which for the last layer is after the final norm; it now
  takes the layer's own output, the same as before for every other layer). The forward pass on the 11 prompts: logits
  within 6.4e-6, the same argmax at every position. The 12 greedy generations of 32 tokens (`test_gen.py --ids`,
  the prompt as `tokenizers`' ids): the same ids as transformers, chosen logits within 1.0e-6.
- **Running it.** `GEN_IDS=1 gen data/llama3.2-1b "<ids>" n`: with `GEN_IDS=1`, `gen` reads empty tokenizer tables
  when a model has none, so its `text:` line is empty. About 6 s for 32 tokens on 16 threads on a busy machine.
- **Left.** The tokenizer (the plan's step 4: the cl100k-style splitter, `ignore_merges`, 280,147 merges of which
  152,403 rebuild a token an earlier rule made, ids not in rule order), `<|begin_of_text|>` first, then the
  BENCHMARK table on an idle machine.

## 2026-12-20: L8, second step: Llama 3's tokenizer in Bend, and the 1B from text

- **The finding that made it small.** Llama 3's 280,147 merges come in the order of the ids of the tokens they make
  (0 of 280,146 steps go down; tiktoken's ranks), so the merge with the lowest rank among a word's adjacent pairs is
  the pair whose bytes make the smallest id. Checked in Python first: the cl100k regex, a whole piece that is a token
  taken as it is (`ignore_merges`), then "merge the adjacent pair with the smallest id", gave `tokenizers`' ids on
  3,010 texts. So the Bend tokenizer needs the vocabulary alone, no merges table: `prep.py` writes `vocab3.txt` (each
  id's bytes, 3.3 MB; it checks the order of the merges first).
- **`llama/tok3.bend`.** The pre-tokenizer over `tok.bend`'s class tags, alternative by alternative in the regex's
  order (contractions in either case, one non-letter then letters, numbers in threes, a space then others then
  newlines, a whitespace run up to its last newline or but its last character); BPE over a Base `Map` from byte strings
  to ids; decoding through a second `Map`. Plain Bend; `make laws` checks it with `--verdict`. Loading the vocabulary
  and encoding three texts: 0.7 s.
- **Gates** (`reference/test_tok3.py`): encoding equal to `tokenizers` on 834 texts (test_tok.py's 68, the README's
  212 lines, 600 random ones over every class the regex tells apart: other scripts' letters and numbers, `ſ`, the
  contractions in both cases, 0x1C-0x1F, `\r`, Unicode spaces, combining marks, emoji); decoding equal on 1,500 random
  id sequences (special ids left out, broken UTF-8 as U+FFFD). All the same on the first run.
- **The 1B from text.** `demo/gen` picks Llama 3's tokenizer when the model has `vocab3.txt` and puts
  `<|begin_of_text|>` first, as `tokenizers` does by default. `gen_ref.py` now asks for the tokenizer's default
  special tokens (nothing for SmolLM2, so its references are the same) and stops at the tokenizer's end-of-text token
  (`models.end_of_text()`: 0 for SmolLM2 base and instruct, 128001 for Llama 3). It had stopped at id 0 for every
  model, and an instruct config's `eos_token_id` names `<|im_end|>` instead, which a plain prompt does not stop at;
  `prep.py` writes the same id into `cfg.txt`, so SmolLM2's files are unchanged. `test_gen.py` on the 1B: the twelve
  prompts' ids, generated ids and text the same as `transformers`, chosen logits within 8.6e-7, the end-of-text stop
  after "Copyright 2024. All rights reserved." included. `test_prompt.py` counts each model's ids with its own
  tokenizer (the 1B has one more, `<|begin_of_text|>`) and skips the chat turn for a model without a template: the
  1B's prompt in one pass has the bits of position by position on 1 and 16 threads.
- **`make check-llama3`** runs the 1B's suite (tokenizer, layer, forward, generation, prompt). CI does not: 2.5 GB.
- **Left of L8.** The chat template of the Instruct checkpoint (it writes the date into the system message), and the
  BENCHMARK table on an idle machine.

## 2026-12-21: bend-ml-llama 0.4.0.0 on BendHub

- Published from `llama/` (`0x5bd8373978fd34d43ab46055500311ed`): Llama 3.2 1B's config and laws, `Cfg`'s two new
  fields (`rs`, `eos`), and `tok3.bend`. A minor version: a program that builds a `Cfg` by hand changes. Checked from a
  folder outside the repository: `demo/hello.bend` on the published package prints transformers' 128 tokens on the
  135M, and `demo/tok3.bend` on it passes `test_tok3.py` (838 texts, 1,500 decodes).

## 2026-12-21: v1.8.0

- PR #24, CI green, merged as d94ad05, tag `v1.8.0`, GitHub release: Llama 3.2 1B with its tokenizer in Bend,
  `bend-ml-llama@0.4.0.0`.

## 2026-12-21: the idle run (v1.8.0 against v1.6.0 and the references, the Llama 3.2 1B, the first token)

- An unattended round on an idle machine, 01:06 to 03:01 (load 0.02, mains power, `performance`): v1.6.0 (`871ed21`)
  and v1.8.0 (`d94ad05`) in the same alternated rounds against transformers, llama.cpp and candle, plus the 1B and the
  512-token runs with v1.8.0. Every system gave the same tokens, but for llama.cpp on the 360M over 512, as always.
  [`BENCHMARK.md`](BENCHMARK.md), the README and its figures now have this run's numbers.
- **The layer on arrays, per token.** 16 threads: 54.6 → 27.0 ms (135M), 102 → 48.2 (360M), 299 → 174 (1.7B), so the
  busy-machine halving of 2026-12-20 holds on an idle one. One thread: 69.2 → 61.0 and 179 → 166, but **812 → 876 on
  the 1.7B**, 8% slower, the ranges apart, the program's own clock agreeing (811 → 875), and its growth per position
  0.10 → 0.19 ms over 128 tokens. Unexplained: the loss to look at first in L10's next step. The 1.7B is the only
  SmolLM2 wider than 1024.
- **Against llama.cpp**: 2.6 to 2.7 times slower on one thread for every model, 1.6 to 2.0 times on 16 (3.6 to 4.0
  with v1.6.0). On 16 threads llama.bend now beats candle on the three SmolLM2 sizes and transformers on the 135M.
- **The Llama 3.2 1B**: 626 / 117 ms per token (1 / 16 threads), against 228 / 71.3 for llama.cpp and 168 / 89.1 for
  transformers; start-up 2.8 s and the lowest peak memory (5.0 GB; 7.4 and 8.9 GB).
- **The first token** of the 77-token prompt, v1.6.0 → v1.8.0: 1.49 → 1.14 s, 3.85 → 3.24, 17.6 → 16.2 on one thread,
  0.99 → 0.55, 2.05 → 1.27, 6.46 → 5.06 on 16, the same ids and logit bits. Raw rows in
  [`bench/2026-12-21-first-token/`](bench/2026-12-21-first-token/).
- v1.6.0's one-thread token is 8 to 9% faster this night than on 2026-11-12 (same generation code; llama.cpp moved by
  1%). I did not find out why; the comparisons above are within the night.
- The thread-count table, the conversation turns and the GPU numbers are still 2026-11-12's and v1.6.0's code; the
  files say so.

## 2026-12-21: a second idle round: the 1.7B's one-thread gap, and v1.8.0 by thread count

- Right after the first round (03:16 to 03:35, load 0.00), v1.6.0 against v1.8.0 on one thread under `perf stat`, 32
  tokens, 5 alternated rounds: the 1.7B 831.6 against 840.9 ms (ranges overlapping), 136.3 and 136.8 G cycles, 577.3
  and 569.8 G instructions; the 360M 174.2 against 164.5 (apart). **The 8% of the first round does not repeat**, so
  BENCHMARK and the README no longer call it a loss. Cache counters: v1.8.0 has a third fewer L1 data misses on the
  1.7B and less than half on the 360M, the same LLC misses. A profile of the 1.7B on one thread: `gemm` 83% (v1.6.0)
  and 85% (v1.8.0); the layer's list functions, about 1.5%, are gone. On one thread the 1.7B is the products.
- **v1.8.0 by thread count** (1 to 22, own clock): two threads halve the one-thread token on every model (0.47 to
  0.54 of it; 0.52 to 0.68 with the lists); the 135M is flat from 4 to 12 threads (23.6 to 24.5 ms), the 360M fastest
  on 12 (45.3), the 1.7B flat from 12 (149 to 153). 16 threads cost the small models 11% and 4% over their best, 22
  threads 22% and 16%. The band rule of `336819b` was chosen on lists; with arrays its counts are no longer the
  turning points (the 135M was best on 8, now anywhere from 4 to 12).
- Raw rows: [`bench/2026-12-21-threads/`](bench/2026-12-21-threads/).

## 2026-12-21: L10's probe again, on v1.8.0 and an idle machine

- The probe of 2026-12-20 (throwaway builds where the products return constants, the end-of-text stop off) on
  v1.8.0, in a third idle round that night (03:43 to 03:51). ms a token, own clock, medians:

  | model, threads | v1.8.0 | layers' products out | every product out |
  |---|---:|---:|---:|
  | 135M, 1 / 4 / 16 | 62.3 / 24.4 / 27.6 | 15.7 / 8.9 / 10.3 | 4.0 / 5.2 / 7.5 |
  | 360M, 1 / 4 / 16 | 169 / 55.9 / 50.0 | 28.9 / 13.2 / 15.1 | 7.4 / 7.2 / 10.6 |
  | 1.7B, 1 / 4 / 16 | 856 / 239 / 155 | 70.5 / 27.9 / 27.1 | 19.8 / 14.8 / 19.4 |

- **Reading.** Outside the products the 135M now spends 4.0, 5.2 and 7.5 ms (10.3, 14.1 and 18.6 on v1.6.0, busy):
  L10 took most of what it aimed at, and that part is 2% to 27% of a token now. What is left is the products, and on
  the small models they stop scaling: the 135M's layers' products take 46.6 ms on one thread, 15.5 on 4 and 17.3 on
  16; the 360M's 140, 42.7 and 35.0; the 1.7B's 785, 211 and 128. The head is 19% of the 135M's one-thread token.
- **Next.** The products' parallel split on the small models (seven products a layer, each its own fork tree over
  bands), not the code around them. Raw rows: [`bench/2026-12-21-probe/`](bench/2026-12-21-probe/).

## 2026-12-21: L8, third step: Llama 3.2 1B Instruct and its chat template in Bend

- **The checkpoint.** `unsloth/Llama-3.2-1B-Instruct` at `5a8abab`, the mirror of the base model; the same
  `tokenizer.json`. `make prep MODEL=llama3.2-1b-instruct` writes its `cfg.txt` (end of text 128001) and `vocab3.txt`.
- **The template** (`llama/tok3.bend`, `chat` and `chat_next`), Meta's without tools: `<|begin_of_text|>`, a system
  turn with "Cutting Knowledge Date: December 2023" and "Today Date: <date>", every message trimmed as Python's
  `strip` does, between its header and `<|eot_id|>`, and the assistant's header to ask for the answer. The text
  between two special tokens is encoded alone, as `tokenizers` splits on them first. transformers writes the day it
  runs; the tests fix the date (`CHAT_DATE` in `reference/models.py`, `GEN_DATE` in `demo/gen.bend`, both 26 Jul
  2024, the template's own default without a clock). A special token typed inside a message is encoded as text.
- **The stop.** A chat answer ends at `<|eot_id|>` (128009) or `<|eom_id|>` (128008), as the checkpoint's
  `generation_config.json`; SmolLM2's chats still end at `<|im_end|>` (`turn_end` in `llama/gen.bend`).
- **Result.** `make check-llama3-chat`: the twelve chat prompts give transformers' ids and text (chosen logits within
  1.1e-6), and the three conversations of three turns, their caches kept, give the ids and logit bits of each turn
  run again as one prompt, sampled too. `make check` on the 135M, the 135M-Instruct's chat tests and
  `make check-llama3` pass unchanged.
- **Left of L8.** Nothing but a release: the BENCHMARK has the 1B since this morning's idle run.

## 2026-12-22: bend-ml-llama 0.4.1.0 on BendHub

- Release checks on devel: `make laws` (every file `ALL PROOFS CHECK`, the bad programs rejected), `make check` on
  the 135M, `make bits` on 16 threads and on one (every output identical), the 360M's twelve generations,
  `make check-llama3`, `make check-llama3-chat` and the 135M-Instruct's chat tests: 0 failures.
- Published from `llama/` (`0x28d4b52339c956db4dde62d14b4c6fab`; the first try timed out uploading and published
  nothing): Llama 3.2-Instruct's chat template and `turn_end`, functions added, nothing changed, so a minor of the
  fourth number. Checked from a folder outside the repository: `demo/hello.bend` on the published package prints
  transformers' 128 tokens on the 135M, and the published `tok3.bend`'s `chat` gives `apply_chat_template`'s ids for
  two conversations (one with a system message, one with three turns, trimmed content and non-ASCII text).

## 2026-12-22: v1.9.0

- PR #25, CI green, merged as 5784cdd, tag `v1.9.0`, GitHub release: Llama 3.2 1B Instruct's chat template in Bend,
  `bend-ml-llama@0.4.1.0`, and BENCHMARK and the README on the idle run of v1.8.0.

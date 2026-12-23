<p align="center">
  <img src="docs/media/banner.svg" alt="llama.bend: Llama models in Bend 2. Shapes in the types, laws checked by the kernel, the same tokens as PyTorch." width="100%">
</p>

<p align="center">
  <a href="https://github.com/nuxyel/llama.bend/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/nuxyel/llama.bend/ci.yml?branch=main&style=flat-square&label=ci&labelColor=4d4a44&color=7e9a5e" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-8b83b5?style=flat-square&labelColor=4d4a44" alt="MIT license"></a>
  <a href="https://bend-lang.com"><img src="https://img.shields.io/badge/Bend-2.0.40-8b83b5?style=flat-square&labelColor=4d4a44" alt="Bend 2.0.40"></a>
  <img src="https://img.shields.io/badge/laws%20proved-28-7e9a5e?style=flat-square&labelColor=4d4a44" alt="28 laws proved">
</p>

**llama.bend** runs Llama-architecture language models in [Bend 2](https://bend-lang.com): SmolLM2-135M, SmolLM2-360M
and SmolLM2-1.7B, base and instruct, on the CPU, with the same greedy tokens as PyTorch (`transformers`). One typed
package, [`llama/`](llama/), runs all three sizes; only the config changes between them. Every weight matrix has its shape in its
type, computed from that config, so a weight in the wrong place does not compile, and the structural guarantees
(which key/value head each query head reads, that position t sees exactly positions 0..t, that the cache never writes
past its room, that the weights cover the checkpoint) are laws that Bend's kernel checks. The package is on BendHub as
`bend-ml-llama`; it builds on [bend-ml](https://github.com/nuxyel/bend-ml).

llama.bend is models and inference: loading the weights, the forward pass, the KV cache, the tokenizer and generation.
Training them is out of its scope: that is [BendTorch](https://github.com/nuxyel/bendtorch)'s, which fine-tunes
SmolLM2-135M and 360M against PyTorch in Bend 2.

<p align="center"><img src="docs/media/deck/frames/01-title.webp" alt="llama.bend v1.8: 28 laws proved, 4 models in one package, 0 different tokens against transformers" width="90%"></p>

## 01 · A weight in the wrong place is a type error

<p align="center"><img src="docs/media/shots/bad-weight.png" alt="bend rejects a layer whose q and k projections are swapped: expected Bands&lt;576n, 576n&gt;, observed Bands&lt;192n, 576n&gt;" width="85%"></p>

```python
# the weights of one layer, with their shapes from the config c (row = output, as PyTorch stores them)
type LW<-c: Cfg> is Type:
  LW{ln1: List<&2, F32>, q: TA.Bands<Cfg.dim(c), Cfg.dim(c)>, k: TA.Bands<Cfg.kvw(c), Cfg.dim(c)>, ...}
```

SmolLM2-135M has 9 query heads but only 3 key/value heads, so its `q` is 576 × 576 and its `k` is 192 × 576. Swapping
them ([`tests/bad_weight.bend`](tests/bad_weight.bend)) is rejected before anything runs. The same goes for the
key/value cache: its type `KV<cap, t>` carries its capacity and the number of positions written, and every write asks
for a proof that the position is below the capacity. A third write into a cache made for two positions needs a proof
that 2 < 2 ([`tests/bad_cap.bend`](tests/bad_cap.bend)):

<p align="center"><img src="docs/media/shots/bad-cap.png" alt="bend rejects a third write into a cache made for two positions: expected True, observed False" width="85%"></p>

The proofs are erased when the program is compiled: they cost nothing at run time. `make laws` checks that both
programs are rejected.

## 02 · Laws, not trust

<p align="center"><img src="docs/media/shots/law-gqa.png" alt="The law gqa_head as written in the source, and ALL PROOFS CHECK" width="85%"></p>

| Law | In plain language |
|---|---|
| `gqa_head` | with g query heads per key/value head, query head j·g + i reads key/value head j, the mapping `transformers` uses; proved over `Nat.div` itself |
| `causal`, `read_len` | at position t, attention scores exactly t + 1 keys, positions 0..t, one per position written |
| `kv_room` | a cache made for `cap` positions holds every position below `cap` inside its arrays, so a write never wraps around onto position 0 |
| `groups_len`, `kv_heads`, `arrays_len` | the query heads form exactly one group per key/value head, and an empty cache holds one array of keys and one of values per key/value head |
| `head_split` | a head splits into the two halves that RoPE rotates together and joins back unchanged; the config stores half a head, so a head is always even |
| `sample_below` | a token drawn with temperature, top-k and top-p is an id of the logits it was drawn from, whatever the settings and the draw |
| `layout_135m`, `layout_360m`, `layout_1_7b` | the shapes the types give to the weights add up to the number of values in each checkpoint (134,515,008, 361,821,120 and 1,711,376,384); the loader stops on any file whose size differs from its type |

Each one is explained at length in [`llama/README.md`](llama/README.md#the-laws-in-plain-language), next to the
arithmetic lemmas they use. `bend llama/main.bend --verdict` checks them again with Bend's kernel proved in Lean, with
no `@unsafe`, no `?TODO` and no axioms. The numbers are a different matter: `F32` is not a real number, so the numerics
are tested against PyTorch instead of proved.

## 03 · It runs, and it computes the same thing

<p align="center"><img src="docs/media/shots/gen.png" alt="SmolLM2-1.7B in Bend generates 'The capital of France is Paris.'" width="85%"></p>

All against `transformers` 5.19 in F32 with eager attention, by the scripts in [`reference/`](reference/):

| | SmolLM2-135M | SmolLM2-360M | SmolLM2-1.7B |
|---|---|---|---|
| config | 3 key/value heads × 3 query heads, 30 layers | 5 × 3, 32 layers | 32 × 1, 24 layers, RoPE base 130,000 |
| logits, worst error relative to the largest logit (11 prompts) | 2.1e-5 | 4.8e-5 | 8.3e-5 |
| argmax at each of the 88 positions | the same | the same | the same |
| 32 greedy tokens and decoded text (12 prompts) | identical | identical | identical |

The instruct checkpoints run on the same package and pass the same tests, and answer a chat turn as `transformers`
does (`generate` over `apply_chat_template`'s ids, stopping after `<|im_end|>`). A conversation of several turns keeps
its caches, so a turn runs its own ids and nothing before them, and every answer is still the one `transformers`
generates from the whole conversation:

| | SmolLM2-135M-Instruct | SmolLM2-360M-Instruct | SmolLM2-1.7B-Instruct |
|---|---|---|---|
| logits, worst error relative to the largest logit (11 prompts) | 4.0e-6 | 1.4e-5 | 6.2e-5 |
| argmax at each of the 88 positions | the same | the same | the same |
| 32 greedy tokens and decoded text (12 prompts) | identical | identical | identical |
| one chat turn: the template's ids, up to 32 greedy tokens and the decoded text (12 messages) | identical | identical | identical |
| three conversations of three turns, the caches kept: at every turn the conversation's ids, up to 24 greedy tokens and the answer's text | identical | identical | identical |

The tokenizer is written in Bend too (SmolLM2's digit split, the GPT-2 regex and 48,900 merges). It gives the same ids
as `tokenizers` on 68 fixed texts and 600 random ones, and decodes like it on 1,500 random id sequences, most of them
invalid UTF-8. SmolLM2-Instruct's chat template, written in Bend on that tokenizer, gives the same ids as `transformers`'
`apply_chat_template` on 13 conversations, with and without the generation prompt. Sampling (temperature, top-k, top-p,
a seeded generator written in Bend) gives the same tokens and logit bits as a Python twin that repeats it operation
for operation: 180 draws on made-up logits (1 to 49,152 of them, with and without ties) and 92 draws of the 135M,
whose top-k candidates are also the top-k of `transformers`' logits for the same tokens.

## 04 · How it compares

<p align="center"><img src="docs/media/deck/frames/02-vs-references.webp" alt="SmolLM2-1.7B, ms per token over 128 tokens: llama.cpp 325 and 101, transformers 235 and 142, candle 297 and 302, llama.bend 876 and 174, on 1 and 16 threads" width="90%"></p>

<p align="center"><img src="docs/media/deck/frames/03-three-models.webp" alt="ms per token for the four models on 1 and 16 threads, llama.bend next to transformers, llama.cpp and candle" width="90%"></p>

<p align="center"><img src="docs/media/deck/frames/04-flat-cost.webp" alt="Over 512 tokens a token costs a little more: growth per cached position between 0.04 and 0.13 ms" width="90%"></p>

<p align="center"><img src="docs/media/deck/frames/05-startup.webp" alt="SmolLM2-1.7B, load and generate one token: llama.bend 3.2 s, the others 0.7 to 3.4 s; peak memory 6.9 GB, the lowest" width="90%"></p>

Every system generates the same tokens. On the 1.7B llama.bend is 2.7 times slower than llama.cpp on one thread and
1.7 times on 16; on the 135M, 2.6 and 2.0 times; on the 360M, 2.6 and 1.7; on the Llama 3.2 1B, 2.7 and 1.6
(2026-12-21, v1.8.0, Bend 2.0.40, an idle machine). On 16 threads it is faster than candle on the three SmolLM2 sizes
and than `transformers` on the 135M. Loading the 1.7B and generating one token takes 3.2 s, about what `transformers`
and candle take, with the lowest peak memory of the four. The machine, the versions and every number are in
[`BENCHMARK.md`](BENCHMARK.md).

Since v1.7.0 each layer works on arrays instead of lists. Against v1.6.0 in the same night's rounds, a token on 16
threads takes 51%, 53% and 42% less (135M, 360M, 1.7B: 54.6 → 27.0, 102 → 48.2 and 299 → 174 ms), and on one thread
12% and 7% less on the two small models. On one thread the 1.7B came out 8% slower that night (812 → 876 ms), but a
second idle round right after put the two 1.1% apart with the same cycles: on one thread the 1.7B is almost all
weight products, which the arrays do not touch.

A prompt runs through each layer in one pass (`llama/prompt.bend`), with the bits of the position-by-position path
it replaced, and since v1.7.1 the pass works on arrays too: the first token of a 77-token prompt comes after 1.1 s on
the 135M on one thread (4.7 s by position, 1.5 s with v1.6.0), 3.2 s on the 360M (12.7, 3.9) and 16 s on the 1.7B
(65, 18); on 16 threads after 0.55, 1.3 and 5.1 s (3.9, 7.2 and 20.8 by position; 0.99, 2.0 and 6.5 with v1.6.0). In a
conversation the caches stay, and a later turn's first token comes 2.4 to 6.7 times sooner than from the
conversation run again: a second turn answers after 0.32 s on the 135M-Instruct on 16 threads instead of 0.78 s,
and after 1.9 s on the 1.7B-Instruct instead of 4.8 s. I did not measure the other systems' time to the first
token.

16 threads is not the fastest count for the two small models: on 12 threads the 135M takes 23.6 ms per token and the
360M 45.3, against 26.1 and 47.3 on 16, and two threads now halve the one-thread token on every model. The table from
1 to 22 threads is in [`BENCHMARK.md`](BENCHMARK.md), and section 05 says how to ask for a count.

Bend 2.0.40 against 2.0.39 on the same commit, by `scripts/bench_compare.sh` on 2026-11-12 (the 135M, 128 tokens, 5
alternated rounds): 79.1 against 82.5 ms on one thread and 60.1 against 58.9 on 16, 4.1% faster and 2.0% slower, both
pairs of ranges apart. Start-up is faster with 2.0.40 (0.42 s against 0.49 on one thread, 2026-11-07). The earlier
releases are in [`bench/history.md`](bench/history.md): 2.0.39 was faster than 2.0.38 on 16 threads (51.6 against
58.7 ms on the 135M, 2026-10-24), and 2.0.36 and 2.0.37 (which carries my fix for parallel code with an erased last
parameter) ran the same commit at the same speed: no def here had the shape that fix is about.

## 05 · Reproduce

Linux x86_64 (or WSL), clang, `curl`. To run the models, Bend is all it takes: 270 MB of disk for the 135M.

```bash
git clone https://github.com/nuxyel/llama.bend.git && cd llama.bend
make setup-bend   # Bend 2.0.40 alone (SHA256-checked); no sudo, no Python
make fetch        # SmolLM2-135M's weights at a pinned revision (SHA256-checked) and the small files in prepared/
bend demo/gen.bend -o gen && ./gen data/smollm2-135m "The capital of France is" 32
./gen data/smollm2-135m "Once upon a time" 32 0.8 50 0.95 42   # sampled: temperature, top-k, top-p, seed
make fetch MODEL=smollm2-135m-instruct   # the instruct checkpoint (270 MB)
./gen data/smollm2-135m-instruct --chat "What is the capital of France?" 32   # one user turn: "The capital of France is Paris."
./gen data/smollm2-135m-instruct --chat - 64   # a conversation: type a turn after "> ", read the answer as it is written; Ctrl-D ends it
make bench        # ms per token, and whether the 128 tokens are transformers' own
```

To check everything against `tokenizers` and `transformers`, the tests need Python 3.14 (the version the pinned
dependencies were tested with) and about 1.6 GB of disk for the 135M: 1.2 GB for the Python venv with PyTorch, 0.4 GB
for the model's files and the test data.

```bash
make setup   # Bend 2.0.40 (SHA256-checked), Lean 4.34.0, the Python venv of reference/; no sudo
make prep    # SmolLM2-135M at a pinned revision into data/smollm2-135m/, checked
make check   # the laws (--verdict), the rejected programs, then every test above against tokenizers and transformers (~4 min)
```

Greedy is the default and `temperature 0` is greedy too. A seed gives the same tokens on every run, on one thread as
on all of them (nothing is kept between draws). `--chat` wraps the prompt in the model's chat template (SmolLM2-Instruct's:
default system message, then the user turn, then the assistant's; Llama 3.2-Instruct's: a system turn with the date)
and stops at the end of the turn (`<|im_end|>`, or `<|eot_id|>` and `<|eom_id|>`); it takes the sampling settings after the token count as well. It is for the
instruct checkpoints: a base model only continues the template's text. With `-` in place of the message, every line
of the standard input is a user turn of one conversation. The caches stay between the turns: a turn's ids go
through the layers in one pass on top of them and the answer follows, so the conversation before it is never run
again. It ends with the input, or when the caches are full (2048 positions, or `GEN_CTX`).

The runtime uses every hardware thread unless told otherwise, and that is not always the fastest count. On my
machine (6 performance cores, 22 threads) the 135M is about as fast on 4 to 12 threads, and 10% faster on 12 than on
16 and 18% faster than on all 22; the 360M is fastest on 12, 4% and 14% faster; the 1.7B wants 12 or more
([`BENCHMARK.md`](BENCHMARK.md), 2026-12-21, v1.8.0). Runtime
options go between `+RTS` and `-RTS`, before the program's arguments:
`./gen +RTS --threads 8 -RTS data/smollm2-135m "Once upon a time" 32`. On a processor with two kinds of cores it
also pays to keep the process on the fast ones: on mine, `taskset -c 0-11 ./gen +RTS --threads 8 -RTS ...` (the
performance cores' twelve threads) took 7% less per token on the 135M and 9% less on the 360M than 8 threads left
to the system (2026-11-12, with each layer on lists; not measured again).

The other models are one variable away: `make prep check MODEL=smollm2-360m`, or `MODEL=smollm2-1.7b`, and each
one's instruct checkpoint (`MODEL=smollm2-360m-instruct`).
Llama 3.2 1B, read from the open mirror `unsloth/Llama-3.2-1B` (2.5 GB): `make prep check-llama3 MODEL=llama3.2-1b`
runs its tokenizer (in Bend, against `tokenizers`), one layer, the forward pass and twelve generations against
`transformers`; its config adds Llama 3's RoPE scaling and its own end-of-text id, the layers are the same code. Its
instruct checkpoint (`unsloth/Llama-3.2-1B-Instruct`): `make prep check-llama3-chat MODEL=llama3.2-1b-instruct` runs
Llama 3.2's chat template, written in Bend, through twelve chat prompts and three conversations of three turns
against `transformers`. The template writes the day into its system message; `GEN_DATE` sets it (26 Jul 2024 by
default, the template's own when it has no clock), so a run is the same on any day.
Every loader reads the downloaded `model.safetensors` itself, so `make prep` writes no copy of the weights;
`make prep F32=1` also writes the F32 copies (`w/<name>.bin`, 6.4 GB for the 1.7B) that `bend-ml-llama@0.2.0.0`'s
loader reads.
`reference/models.py` pins each one to a revision. In your own Bend program:

```python
import bend-ml-llama@0.4.1.0/main.bend as M   # config, layers, model, loader, laws
import bend-ml-llama@0.4.1.0/tok.bend as K    # the tokenizer and the chat template
import bend-ml-llama@0.4.1.0/gen.bend as G    # generation, and a conversation that keeps its caches
```

`make bench` is a one-command benchmark for optimization loops: it builds the generator with the `bend` on your PATH,
generates 128 tokens on the 135M, fails if they differ from `transformers`' (`bench/`), and prints one line
(`ms_per_token=... load_s=... tokens=128 ok`). `MODEL=` and `THREADS=` pick the model and the thread count.

`make bench-gpu` runs the same check on `demo/gen_gpu.bend`, whose matrix · vector products run on the GPU through
bend-ml-tensor-gpu (`bend-ml-tensor-gpu@0.1.5.2` on BendHub). It needs CUDA (`CUDA_HOME`); `GPU=off` runs the
same program with its GPU calls on the CPU threads. It gives the same tokens and logit bits, and it is slower (section 06).

`make media` regenerates the figures on this page from real runs (needs node, ffmpeg and Brave). CI runs `make check`
on every push. `main` holds the released versions; work in progress lives on `devel`.
Contributions are welcome: see [`CONTRIBUTING.md`](CONTRIBUTING.md) (pull requests go to `devel`).

## 06 · Limits

- **Slower than the references** ([`BENCHMARK.md`](BENCHMARK.md), 2026-12-21, v1.8.0, Bend 2.0.40). On the 1.7B over
  128 tokens at 16 threads, llama.bend takes 174 ms per generated token, `transformers` 142 and llama.cpp 101; on one
  thread, 0.88 s against 0.24 and 0.33. On every model a token costs 2.6 to 2.7 times llama.cpp's on one thread and
  1.6 to 2.0 times on 16. The cost of a token grows a little with the position (0.13 ms per cached position at most;
  on the 135M at 16 threads the last quarter of 512 tokens costs about twice the first). What remains is the weight products.
  Loading the 1.7B and generating one token takes 3.2 s, against 3.4 s for `transformers` and 0.7 s for llama.cpp.
  Peak memory 6.9 GB at 16 threads, the lowest of the four.
- **More threads are not always faster.** The runtime takes every hardware thread unless told otherwise, and on my
  22-thread machine a token of the 135M and of the 360M takes 22% and 16% longer that way than on their fastest
  count, 12 (section 05; 2026-12-21, v1.8.0). I measured this on one processor, with performance and efficiency cores; the rule that cuts the
  model into bands by thread count was chosen there.
- **The GPU path is slower than the CPU** (idle machine, 2026-11-07, Bend 2.0.40, [`NOTES.md`](NOTES.md)). With the products on an RTX
  4050 Laptop, over 128 tokens by the program's own clock, the 135M takes 182 ms per token and the 360M 228, against 60.1
  and 107 on 16 CPU threads over the same 128 tokens: every product is a GPU call with a fixed cost of about 1 ms, and
  generation has one vector a token to amortize it over. The 1.7B does not fit in the card's 6 GB; with
  `+RTS --gpu 12GB -RTS` it runs oversubscribed at 1.56 s per token against 0.30 on 16 CPU threads, with 7.6 GB of host
  memory (2026-11-01, Bend 2.0.39).
- A conversation ends when its caches are full (2048 positions unless `GEN_CTX` says otherwise): nothing is dropped
  from its start to make room. It keeps the ids it ran, where `transformers` would encode each answer's text again;
  on the instruct checkpoints the two are the same ids at every turn tested, and a base model's continuations do
  not always encode back. `--chat` sends the template's default system message; one's own is not in `gen` yet (the
  template in Bend takes it: `reference/test_chat.py`). Sampling matches its Python twin, not `transformers`' own
  sampler (whose random numbers are PyTorch's); it runs on the CPU path only (`gen_gpu.bend` stays greedy), needs a
  top-k (k >= 1), and its cost grows with k (not timed yet). A special token written inside a chat message is encoded
  as text. The vectors between layers are lists whose length is not in their type, and the numerics are tested, never
  proved.

## Where things are

| Path | What |
|---|---|
| [`llama/`](llama/) | the package `bend-ml-llama`: config, layers, model, loader and laws (`main.bend`), the tokenizer and chat template (`tok.bend`, `unicode.bend`), the prompt in one pass (`prompt.bend`), the generation loop (`gen.bend`) and the entry that publishes them together (`package.bend`), on BendHub as `bend-ml-llama@0.4.1.0`; beside them, the fast loader the demos use (`load.bend`) |
| [`llama/gpu.bend`](llama/gpu.bend) | generation with the products on the GPU (bend-ml-tensor-gpu), outside the package and its laws |
| [`demo/`](demo/) | programs on the package: `gen.bend` (generation: greedy, sampled, a chat turn or a conversation), `gen_gpu.bend` (greedy on the GPU), `hello.bend` (the smallest one, on the package's files alone), and `tok.bend`, `forward.bend`, `layer_test.bend` and `sample_test.bend` (what the tests read) |
| [`tests/`](tests/) | programs that must not compile |
| [`reference/`](reference/) | download and preparation, the `transformers` and `tokenizers` oracles, the tests |
| [`BENCHMARK.md`](BENCHMARK.md) | the numbers in section 04, with the machine and the method |
| [`NOTES.md`](NOTES.md) | every finding, measurement and decision, by date |
| [`docs/plan.md`](docs/plan.md), [`docs/bendtorch.md`](docs/bendtorch.md) | the milestones; what a backward pass would need |
| [`docs/upstream/`](docs/upstream/) | the programs behind my open `bendlang/bend` issues |

## Upstream

While building bend-ml I found that a parallel let became sequential when its def's last parameter was erased
([bendlang/bend#1374](https://github.com/bendlang/bend/issues/1374)). My fix,
[#1377](https://github.com/bendlang/bend/pull/1377), is in Bend 2.0.37 and later; this project runs on 2.0.40.

Getting the prompt's pass to use its threads, I measured what a small parallel let costs on many of them: the
runtime wakes every worker thread for it, and the sequential code after it runs slower
([bendlang/bend#2141](https://github.com/bendlang/bend/issues/2141), open). The program that shows it is in
[`docs/upstream/`](docs/upstream/); the pass runs those lets in sequence since then.

<p align="center"><sub>MIT · Renan Vinícius (@nuxyel) · the visual identity is bend-ml's, in Bend's own colours · the launch video (v1.0): <a href="https://github.com/nuxyel/llama.bend/releases/download/v1.0.0/llama.bend.mp4">llama.bend.mp4</a></sub></p>

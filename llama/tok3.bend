# bend-ml-llama, Llama 3's tokenizer in Bend: its pre-tokenizer (the cl100k-style regex of tokenizer.json, below)
# over bytes, then byte-level BPE with `ignore_merges`, and decoding.
#
#   import ./tok3.bend as T
#   tb : T.T3 <- T.load(dir)      # vocab3.txt of a model directory (reference/prep.py)
#   T.encode(tb, "Once upon a time")
#   T.decode(tb, ids)             # special tokens (ids from 128,000) left out
#
# Llama 3's 280,147 merges come in the order of the ids of the tokens they make (tiktoken's ranks; prep.py checks
# it), so the merge with the lowest rank among a word's adjacent pairs is the pair whose bytes make the token with the
# smallest id. The tokenizer needs only the vocabulary: no merges table. A piece that is a token as a whole is that
# token (`ignore_merges`). Checked in Python against `tokenizers` on 3,010 texts before this file was written, and
# this file by reference/test_tok3.py through demo/tok3.bend.
#
# The regex, alternatives tried in order at each position:
#   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}{1,3} | ' '?[^\s\p{L}\p{N}]+[\r\n]* |
#   \s*[\r\n]+ | \s+(?!\S) | \s+
# over the classes of tok.bend (0 letter, 1 number, 2 other, 3 whitespace, 4 the end), with its tags (byte +
# 256·class + 2048·continuation). Known limits, as in tok.bend: a special token written as text is not recognized.

import Base
import ./tok.bend as K
import ./unicode.bend as U

# ---- the tables: token bytes -> id (encoding), id -> bytes (decoding) ----

type T3 is Data:
  T3{enc: Map<&2, Nat>, dec: Map<&2, List<&2, U32>>}

# a byte string as a map key: one character per byte
def key(bs: List<&2, U32>) -> String:
  match bs:
    case Nil{}:
      SNil{}
    case Con{+b, t}:
      SCon{Chr{b}, key(t)}

type TB is Data:
  TB{bs: List<&2, U32>, rest: List<&2, Nat>}

def take_bytes(n: Nat, ns: List<&2, Nat>, acc: List<&2, U32>) -> TB:
  match n ns:
    case 1n+p Con{+b, t}:
      take_bytes(p, t, U32.from_nat(b) <> acc)
    case _ _:
      TB{List.reverse(&2, U32, acc), ns}

def TB.then(-R: Type, tb: TB, k: List<&2, U32> -> List<&2, Nat> -> R) -> R:
  match tb:
    case TB{bs, rest}:
      k(bs, rest)

# ids id, id + 1, ...: each "n b1 .. bn" of vocab3.txt
def build(fuel: Nat, +id: Nat, ns: List<&2, Nat>, enc: Map<&2, Nat>, dec: Map<&2, List<&2, U32>>) -> T3:
  match fuel ns:
    case 1n+p Con{+n, t}:
      TB.then(T3, take_bytes(n, t, Nil{}), +bs => rest =>
        build(p, 1n+id, rest, Map.set(&2, Nat, enc, key(bs), id), Map.set(&2, List<&2, U32>, dec, Nat.show(id), bs)))
    case _ _:
      T3{enc, dec}

def tables(ns: List<&2, Nat>) -> T3:
  match ns:
    case Con{+count, t}:
      build(count, 0n, t, Map.new(&2, Nat), Map.new(&2, List<&2, U32>))
    case Nil{}:
      T3{Map.new(&2, Nat), Map.new(&2, List<&2, U32>)}

# the tables of the model in dir (vocab3.txt, written by reference/prep.py)
def load(+dir: String) -> IO(T3):
  do IO<T3>:
    bs : List<&2, U32> <- K.read_bytes(dir ++ "/vocab3.txt")
    return tables(K.nums(bs))

# ---- the pre-tokenizer ----

type PR is Data:
  PR{piece: List<&2, U32>, rest: List<&2, U32>}

def pr_of(p: List<&2, U32> & List<&2, U32>) -> PR:
  match p:
    case Tuple{a, b}:
      PR{a, b}

def PR.then(-R: Type, p: PR, k: List<&2, U32> -> List<&2, U32> -> R) -> R:
  match p:
    case PR{a, b}:
      k(a, b)

def byte_of(+c: U32) -> U32:
  U32.mod(c, 256)

def hb(xs: List<&2, U32>) -> U32:
  K.head_u32(xs)

def is_nl(+b: U32) -> Bool:
  Bool.or(U32.is_eq(b, 10), U32.is_eq(b, 13))

# a lower-case ASCII letter, either case
def ci(+b: U32, +lower: U32) -> Bool:
  Bool.or(U32.is_eq(b, lower), U32.is_eq(b, (lower - 32 : U32)))

# 's 't 'm 'd (2 bytes), 're 've 'll (3), either case, or 0
def contr3(+q: Bool, +b: U32, +c: U32) -> Nat:
  K.sel(Bool.and(q, Bool.or(Bool.or(ci(b, 115), ci(b, 116)), Bool.or(ci(b, 109), ci(b, 100)))), 2n, K.sel(Bool.and(q, Bool.or(Bool.or(Bool.and(ci(b, 114), ci(c, 101)), Bool.and(ci(b, 118), ci(c, 101))), Bool.and(ci(b, 108), ci(c, 108)))), 3n, 0n))

def contr_len(+xs: List<&2, U32>) -> Nat:
  contr3(U32.is_eq(hb(xs), 39), hb(K.tail_l(xs)), hb(K.tail_l(K.tail_l(xs))))

# the class of the second character
def sc_of(p: List<&2, U32> & List<&2, U32>) -> Nat:
  match p:
    case Tuple{c, rest}:
      K.head_class(rest)

def second_class(+xs: List<&2, U32>) -> Nat:
  sc_of(K.one_char(xs))

# up to k characters of class 1 (numbers); ok: whether the next one is
def nums_k(k: Nat, ok: Bool, +xs: List<&2, U32>, acc: List<&2, U32>) -> PR:
  match k ok:
    case 1n+p True{}:
      PR.then(PR, pr_of(K.one_char(xs)), c => +rest =>
        nums_k(p, Nat.is_eq(K.head_class(rest), 1n), rest, List.append(&2, U32, acc, c)))
    case _ _:
      PR{acc, xs}

# a run of \r and \n bytes
def nl_span(xs: List<&2, U32>, ok: Bool, acc: List<&2, U32>) -> PR:
  match xs ok:
    case Con{c, +t} True{}:
      nl_span(t, is_nl(hb(t)), c <> acc)
    case _ _:
      PR{List.reverse(&2, U32, acc), xs}

# others then \r\n: [^\s\p{L}\p{N}]+[\r\n]*
def others_nl(+xs: List<&2, U32>) -> PR:
  PR.then(PR, pr_of(K.span_cls(xs, 2n)), o => +rest =>
    PR.then(PR, nl_span(rest, is_nl(hb(rest)), Nil{}), n => rest2 =>
      PR{List.append(&2, U32, o, n), rest2}))

# the index after the last \r or \n of xs (0 if none); i: the index of the byte in hand
def last_nl(xs: List<&2, U32>, +i: Nat, +best: Nat) -> Nat:
  match xs:
    case Nil{}:
      best
    case Con{+c, t}:
      last_nl(t, 1n+i, K.sel(is_nl(byte_of(c)), 1n+i, best))

def ws_end(end: Bool, +run: List<&2, U32>, +rest: List<&2, U32>, +n: Nat, +l: Nat) -> PR:
  match end:
    case True{}:
      PR{run, rest}
    case False{}:
      Bool.pick(PR, Nat.is_lt(l, n), PR{List.take(&2, U32, run, Nat.sub(n, l)), List.append(&2, U32, List.drop(&2, U32, run, Nat.sub(n, l)), rest)}, PR{run, rest})

# a whitespace run: up to its last newline (\s*[\r\n]+); else all of it at the end of the text, all but its last
# character before anything else (\s+(?!\S)), or the one character (\s+)
def ws_pick(+run: List<&2, U32>, +rest: List<&2, U32>, +nl: Nat) -> PR:
  match nl:
    case 1n+p:
      PR{List.take(&2, U32, run, nl), List.append(&2, U32, List.drop(&2, U32, run, nl), rest)}
    case 0n:
      ws_end(Nat.is_eq(K.head_class(rest), 4n), run, rest, List.length(&2, U32, run), K.lcl(run, 0n))

def ws(+xs: List<&2, U32>) -> PR:
  PR.then(PR, pr_of(K.span_cls(xs, 3n)), +run => +rest =>
    ws_pick(run, rest, last_nl(run, 0n, 0n)))

# 0 contraction, 1 letters, 2 one character then letters, 3 numbers, 4 space then others, 5 others, 6 whitespace
def kind3(+nc: Nat, +cls: Nat, +b: U32, +c2: Nat) -> Nat:
  K.sel(Nat.is_lt(0n, nc), 0n,
  K.sel(Nat.is_eq(cls, 0n), 1n,
  K.sel(Bool.and(Bool.and(Bool.or(Nat.is_eq(cls, 2n), Nat.is_eq(cls, 3n)), Bool.not(is_nl(b))), Nat.is_eq(c2, 0n)), 2n,
  K.sel(Nat.is_eq(cls, 1n), 3n,
  K.sel(Bool.and(U32.is_eq(b, 32), Nat.is_eq(c2, 2n)), 4n,
  K.sel(Nat.is_eq(cls, 2n), 5n, 6n))))))

def char_letters(+xs: List<&2, U32>) -> PR:
  PR.then(PR, pr_of(K.one_char(xs)), c => rest =>
    PR.then(PR, pr_of(K.span_cls(rest, 0n)), l => rest2 =>
      PR{List.append(&2, U32, c, l), rest2}))

def space_others(xs: List<&2, U32>) -> PR:
  match xs:
    case Con{c, t}:
      PR.then(PR, others_nl(t), o => rest => PR{c <> o, rest})
    case Nil{}:
      PR{Nil{}, Nil{}}

def nt3(kind: Nat, +xs: List<&2, U32>, +nc: Nat) -> PR:
  match kind:
    case 0n:
      PR{List.take(&2, U32, xs, nc), List.drop(&2, U32, xs, nc)}
    case 1n:
      pr_of(K.span_cls(xs, 0n))
    case 2n:
      char_letters(xs)
    case 3n:
      nums_k(3n, True{}, xs, Nil{})
    case 4n:
      space_others(xs)
    case 5n:
      others_nl(xs)
    case _:
      ws(xs)

def next3(+xs: List<&2, U32>) -> PR:
  match xs:
    case Nil{}:
      PR{Nil{}, Nil{}}
    case Con{+c, t}:
      nt3(kind3(contr_len(xs), K.class_of(c), byte_of(c), second_class(xs)), xs, contr_len(xs))

# the pieces; fuel >= their count
def split3(fuel: Nat, p: PR) -> List<&2, List<&2, U32>>:
  match fuel p:
    case 1n+f PR{Con{h, t}, +rest}:
      Con{h, t} <> split3(f, next3(rest))
    case _ _:
      Nil{}

def pieces(+bs: List<&2, U32>) -> List<&2, List<&2, U32>>:
  split3(List.length(&2, U32, bs), next3(K.tag_all(U.non_letters(), bs)))

# ---- BPE: the adjacent pair that makes the smallest id merges first ----

def none() -> Nat:
  999999999n

def snd_n(r: Map<&2, Nat> & Nat) -> Nat:
  match r:
    case Tuple{m2, x}:
      x

def get(+m: Map<&2, Nat>, +k: String) -> Nat:
  snd_n(Map.get(Nat, none(), m, k))

# a part of a word: its bytes as a key, and its id
type P is Data:
  P{k: String, id: Nat}

# the best pair so far: its id and position (none: no pair is a token)
type Best is Data:
  Best{id: Nat, at: Nat}

def best_of(+cand: Nat, +i: Nat, b: Best) -> Best:
  match b:
    case Best{+id, +at}:
      Bool.pick(Best, Nat.is_lt(cand, id), Best{cand, i}, Best{id, at})

def scan(+m: Map<&2, Nat>, ps: List<&2, P>, +i: Nat, b: Best) -> Best:
  match ps:
    case Con{P{+k1, id1}, Con{P{+k2, +id2}, t}}:
      scan(m, Con{P{k2, id2}, t}, 1n+i, best_of(get(m, k1 ++ k2), i, b))
    case _:
      b

# parts i and i + 1 become one part with the given id
def merge_at(ps: List<&2, P>, i: Nat, +id: Nat) -> List<&2, P>:
  match ps i:
    case Con{P{k1, id1}, Con{P{k2, id2}, t}} 0n:
      P{k1 ++ k2, id} <> t
    case Con{h, t} 1n+p:
      h <> merge_at(t, p, id)
    case _ _:
      ps

def ids_of(ps: List<&2, P>) -> List<&2, Nat>:
  match ps:
    case Nil{}:
      Nil{}
    case Con{P{k, id}, t}:
      id <> ids_of(t)

def bpe_step(fuel: Nat, +m: Map<&2, Nat>, +ps: List<&2, P>, b: Best) -> List<&2, Nat>:
  match fuel b:
    case 1n+f Best{+id, +at}:
      Bool.pick(List<&2, Nat>, Nat.is_eq(id, none()), ids_of(ps), bpe_step(f, m, merge_at(ps, at, id), scan(m, merge_at(ps, at, id), 0n, Best{none(), 0n})))
    case _ _:
      ids_of(ps)

def parts(+m: Map<&2, Nat>, bs: List<&2, U32>) -> List<&2, P>:
  match bs:
    case Nil{}:
      Nil{}
    case Con{+b, t}:
      P{SCon{Chr{b}, SNil{}}, get(m, SCon{Chr{b}, SNil{}})} <> parts(m, t)

def bpe_parts(+m: Map<&2, Nat>, +ps: List<&2, P>) -> List<&2, Nat>:
  bpe_step(List.length(&2, P, ps), m, ps, scan(m, ps, 0n, Best{none(), 0n}))

# a piece's ids: the whole piece if it is a token (ignore_merges), else BPE over its bytes
def bpe_whole(+whole: Nat, +m: Map<&2, Nat>, +bs: List<&2, U32>) -> List<&2, Nat>:
  Bool.pick(List<&2, Nat>, Nat.is_eq(whole, none()), bpe_parts(m, parts(m, bs)), whole <> Nil{})

def untag(xs: List<&2, U32>) -> List<&2, U32>:
  match xs:
    case Nil{}:
      Nil{}
    case Con{+c, t}:
      byte_of(c) <> untag(t)

def enc_pieces(+m: Map<&2, Nat>, ws: List<&2, List<&2, U32>>) -> List<&2, Nat>:
  match ws:
    case Nil{}:
      Nil{}
    case Con{+w, t}:
      List.append(&2, Nat, bpe_whole(get(m, key(untag(w))), m, untag(w)), enc_pieces(m, t))

# the ids of a text (no <|begin_of_text|>: the caller adds it, as `tokenizers` does with add_special_tokens)
def encode(tb: T3, text: String) -> List<&2, Nat>:
  match tb:
    case T3{+enc, dec}:
      enc_pieces(enc, pieces(K.utf8_of(String.to_list(text))))

# ---- decoding ----

def snd_l(r: Map<&2, List<&2, U32>> & List<&2, U32>) -> List<&2, U32>:
  match r:
    case Tuple{d2, x}:
      x

def dec_get(+d: Map<&2, List<&2, U32>>, +id: Nat) -> List<&2, U32>:
  snd_l(Map.get(List<&2, U32>, Nil{}, d, Nat.show(id)))

def dec_bytes(+d: Map<&2, List<&2, U32>>, ids: List<&2, Nat>) -> List<&2, U32>:
  match ids:
    case Nil{}:
      Nil{}
    case Con{+id, t}:
      List.append(&2, U32, Bool.pick(List<&2, U32>, Nat.is_lt(id, 128000n), dec_get(d, id), Nil{}), dec_bytes(d, t))

# the text of ids, special tokens left out, bytes that are not valid UTF-8 as U+FFFD
def decode(tb: T3, ids: List<&2, Nat>) -> String:
  match tb:
    case T3{enc, +dec}:
      K.decode_bytes(dec_bytes(dec, ids))

# ---- Llama 3.2-Instruct's chat template ----
# The template of tokenizer_config.json in unsloth/Llama-3.2-1B-Instruct (Meta's), without tools: <|begin_of_text|>,
# a system turn of "Cutting Knowledge Date: December 2023\nToday Date: <date>\n\n" and the system message, then
# every message as <|start_header_id|>role<|end_header_id|>\n\n, its content trimmed and <|eot_id|>, and
# <|start_header_id|>assistant<|end_header_id|>\n\n to ask for the answer. `tokenizers` matches the special tokens
# before the pre-tokenizer, so the text between two of them is encoded alone. The date is the caller's: transformers
# writes the day it runs (strftime_now). Known limit: a special token written inside a message is encoded as text.

# Python's str.isspace, which Jinja's trim strips (str.strip)
def ws_cp(+c: U32) -> Bool:
  Bool.or(Bool.or(Bool.or(K.in_range(c, 9, 13), K.in_range(c, 28, 32)), Bool.or(U32.is_eq(c, 133), U32.is_eq(c, 160))),
    Bool.or(Bool.or(U32.is_eq(c, 5760), K.in_range(c, 8192, 8202)), Bool.or(Bool.or(K.in_range(c, 8232, 8233), U32.is_eq(c, 8239)), Bool.or(U32.is_eq(c, 8287), U32.is_eq(c, 12288)))))

def head_ws(s: String) -> Bool:
  match s:
    case SNil{}:
      False{}
    case SCon{Chr{+c}, t}:
      ws_cp(c)

def ltrim(s: String, ws: Bool) -> String:
  match s ws:
    case SCon{c, +t} True{}:
      ltrim(t, head_ws(t))
    case _ _:
      s

def trim(+s: String) -> String:
  String.reverse(ltrim(String.reverse(ltrim(s, head_ws(s))), head_ws(String.reverse(ltrim(s, head_ws(s))))))

def enc_s(+m: Map<&2, Nat>, +s: String) -> List<&2, Nat>:
  enc_pieces(m, pieces(K.utf8_of(String.to_list(s))))

# <|start_header_id|>role<|end_header_id|>
def header(+m: Map<&2, Nat>, +role: String) -> List<&2, Nat>:
  128006n <> List.append(&2, Nat, enc_s(m, role), 128007n <> Nil{})

# one message's turn
def turn(+m: Map<&2, Nat>, +role: String, +content: String) -> List<&2, Nat>:
  List.append(&2, Nat, header(m, role), List.append(&2, Nat, enc_s(m, "\n\n" ++ trim(content)), 128009n <> Nil{}))

def turns(+m: Map<&2, Nat>, ms: List<&2, String>) -> List<&2, Nat>:
  match ms:
    case Con{+r, Con{+c, t}}:
      List.append(&2, Nat, turn(m, r, c), turns(m, t))
    case _:
      Nil{}

# the assistant's turn opened
def ask(+m: Map<&2, Nat>, gen: Bool) -> List<&2, Nat>:
  match gen:
    case True{}:
      List.append(&2, Nat, header(m, "assistant"), enc_s(m, "\n\n"))
    case False{}:
      Nil{}

def system(+m: Map<&2, Nat>, +date: String, +sys: String) -> List<&2, Nat>:
  128000n <> List.append(&2, Nat, header(m, "system"), List.append(&2, Nat, enc_s(m, "\n\nCutting Knowledge Date: December 2023\nToday Date: " ++ date ++ "\n\n" ++ sys), 128009n <> Nil{}))

def chat_sys(is_sys: Bool, +m: Map<&2, Nat>, +date: String, ms: List<&2, String>, +gen: Bool) -> List<&2, Nat>:
  match is_sys ms:
    case True{} Con{r, Con{+c, t}}:
      List.append(&2, Nat, system(m, date, trim(c)), List.append(&2, Nat, turns(m, t), ask(m, gen)))
    case _ ms:
      List.append(&2, Nat, system(m, date, ""), List.append(&2, Nat, turns(m, ms), ask(m, gen)))

def first_is_system(ms: List<&2, String>) -> Bool:
  match ms:
    case Con{+r, t}:
      String.eq(r, "system")
    case Nil{}:
      False{}

# the ids of a conversation (ms: role, content, role, content, ...; a first "system" message is the system message);
# gen: end with the assistant's turn opened
def chat(tb: T3, +date: String, +ms: List<&2, String>, +gen: Bool) -> List<&2, Nat>:
  match tb:
    case T3{+enc, dec}:
      chat_sys(first_is_system(ms), enc, date, ms, gen)

# after an answer (without its <|eot_id|>): <|eot_id|>, the user's next turn and the assistant's turn opened, which
# give chat's ids for the conversation one turn longer, as long as the answer's text encodes back to its ids
def chat_next(tb: T3, +msg: String) -> List<&2, Nat>:
  match tb:
    case T3{+enc, dec}:
      128009n <> List.append(&2, Nat, turn(enc, "user", msg), ask(enc, True{}))

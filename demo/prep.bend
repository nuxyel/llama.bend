# prep: reference/prep.py's four files written by Bend, with no Python. From a model's hf/config.json,
# hf/tokenizer.json and the header of hf/model.safetensors:
#
#   cfg.txt         kv g half f layers vocab, then the F32 bits of rms_norm_eps and rope_theta (prep.py's cfg_line, with
#                   its checks that the model is the Llama the package runs)
#   st.txt          where each tensor's BF16 numbers start in model.safetensors, "<hi> <lo>" per tensor in the loaders'
#                   order, after checking its dtype, shape and length (prep.py's st_index)
#   perm.txt        the model id of each byte, 0 for a byte with no token (prep.py's tables)
#   merges_num.txt  each BPE rule as two symbols of the bend-ml scheme (byte b -> b, rule k's token -> 256 + k)
#
#   bend demo/prep.bend -o .scratch/prep
#   .scratch/prep data/smollm2-135m <out dir>     # the out dir must exist; make check-prep compares it with prep.py's
#
# The JSON reader is bend-ml-json, imported from a sibling bend2-ml checkout until it is on BendHub.

import Base
import ../../bend2-ml/json/main.bend as J

# ---- small things ----

def nat_or(r: J.NatR) -> Nat:
  match r:
    case J.NatR{n, ok}: n

def nat_ok(r: J.NatR) -> Bool:
  match r:
    case J.NatR{n, ok}: ok

def bits_of(r: J.F32R) -> String:
  match r:
    case J.F32R{x, True{}}: U32.show(F32.bits(x))
    case J.F32R{x, False{}}: "?"

def f_ok(r: J.F32R) -> Bool:
  match r:
    case J.F32R{x, ok}: ok

def is_true(j: J.Json) -> Bool:
  match j:
    case J.JTrue{}: True{}
    case other: False{}

# false, null or missing
def is_off(j: J.Json) -> Bool:
  match j:
    case J.JFalse{}: True{}
    case J.JNull{}: True{}
    case J.JErr{m}: True{}
    case other: False{}

def nat_get(+c: J.Json, k: String) -> Nat:
  nat_or(J.nat(J.get(c, k)))

# a message for each check that fails, "" when every one passes
def chk(ok: Bool, msg: String) -> String:
  match ok:
    case True{}: ""
    case False{}: msg ++ "\n"

def hd_pick(b: Bool, +x: Nat, +y: Nat) -> Nat:
  match b:
    case True{}: x
    case False{}: y

# ---- cfg.txt ----

# head_dim when the config gives one, else hidden / heads
def head_dim(+c: J.Json, +hidden: Nat, +heads: Nat) -> Nat:
  hd_pick(nat_ok(J.nat(J.get(c, "head_dim"))), nat_get(c, "head_dim"), Nat.div(hidden, heads))

def cfg_errors(+c: J.Json, +heads: Nat, +kv: Nat, +hidden: Nat, +hd: Nat) -> String:
  chk(String.eq(J.show(J.get(c, "architectures")), "[\"LlamaForCausalLM\"]"), "not a LlamaForCausalLM") ++
  chk(String.eq(J.str(J.get(c, "hidden_act")), "silu"), "hidden_act is not silu") ++
  chk(Bool.and(Nat.is_lt(0n, kv), Nat.is_eq(Nat.mod(heads, kv), 0n)), "heads are not a multiple of the key/value heads") ++
  chk(Nat.is_eq(Nat.mod(hd, 2n), 0n), "the head size is odd") ++
  chk(Nat.is_eq(Nat.mul(heads, hd), hidden), "heads times the head size is not the width") ++
  chk(is_off(J.get(c, "attention_bias")), "attention biases are not supported") ++
  chk(is_off(J.get(c, "mlp_bias")), "MLP biases are not supported") ++
  chk(is_off(J.get(c, "rope_scaling")), "only plain rotate-half RoPE (rope_scaling)") ++
  chk(is_off(J.get(c, "rope_interleaved")), "only plain rotate-half RoPE (rope_interleaved)") ++
  chk(is_true(J.get(c, "tie_word_embeddings")), "the LM head must be the embedding") ++
  chk(f_ok(J.f32(J.get(c, "rms_norm_eps"))), "rms_norm_eps is not an exact F32") ++
  chk(f_ok(J.f32(J.get(c, "rope_theta"))), "rope_theta is not an exact F32")

def cfg_line(+c: J.Json, +heads: Nat, +kv: Nat, +hd: Nat) -> String:
  Nat.show(kv) ++ " " ++ Nat.show(Nat.div(heads, kv)) ++ " " ++ Nat.show(Nat.div(hd, 2n)) ++ " " ++
  Nat.show(nat_get(c, "intermediate_size")) ++ " " ++ Nat.show(nat_get(c, "num_hidden_layers")) ++ " " ++
  Nat.show(nat_get(c, "vocab_size")) ++ " " ++ bits_of(J.f32(J.get(c, "rms_norm_eps"))) ++ " " ++
  bits_of(J.f32(J.get(c, "rope_theta"))) ++ "\n"

# the config's sizes, read once: heads, kv heads, width, head size, feed-forward, layers, vocabulary
type Sz is Data:
  Sz{heads: Nat, kv: Nat, h: Nat, hd: Nat, f: Nat, layers: Nat, vocab: Nat}

def sizes(+c: J.Json) -> Sz:
  +heads = nat_get(c, "num_attention_heads")
  +h = nat_get(c, "hidden_size")
  Sz{heads, nat_get(c, "num_key_value_heads"), h, head_dim(c, h, heads), nat_get(c, "intermediate_size"),
    nat_get(c, "num_hidden_layers"), nat_get(c, "vocab_size")}

# ---- st.txt ----

# a tensor the loaders read: its name in the file and its shape
type Tn is Data:
  Tn{name: String, shape: List<&2, Nat>}

def two(+a: Nat, +b: Nat) -> List<&2, Nat>:
  Con{a, Con{b, Nil{}}}

def one(+a: Nat) -> List<&2, Nat>:
  Con{a, Nil{}}

# prep.py's weights(): emb, then each layer's ln1 q k v o ln2 gate up down, then lnf
def layer_tns(+i: Nat, +h: Nat, +kvw: Nat, +f: Nat, rest: List<&2, Tn>) -> List<&2, Tn>:
  +p = "model.layers." ++ Nat.show(i) ++ "."
  Con{Tn{p ++ "input_layernorm.weight", one(h)},
  Con{Tn{p ++ "self_attn.q_proj.weight", two(h, h)},
  Con{Tn{p ++ "self_attn.k_proj.weight", two(kvw, h)},
  Con{Tn{p ++ "self_attn.v_proj.weight", two(kvw, h)},
  Con{Tn{p ++ "self_attn.o_proj.weight", two(h, h)},
  Con{Tn{p ++ "post_attention_layernorm.weight", one(h)},
  Con{Tn{p ++ "mlp.gate_proj.weight", two(f, h)},
  Con{Tn{p ++ "mlp.up_proj.weight", two(f, h)},
  Con{Tn{p ++ "mlp.down_proj.weight", two(h, f)}, rest}}}}}}}}}

# layers left, from the last one down, onto the tensors after them
def layers_tns(k: Nat, +h: Nat, +kvw: Nat, +f: Nat, acc: List<&2, Tn>) -> List<&2, Tn>:
  match k:
    case 0n: acc
    case 1n++j: layers_tns(j, h, kvw, f, layer_tns(j, h, kvw, f, acc))

def tensors(s: Sz) -> List<&2, Tn>:
  match s:
    case Sz{+heads, +kv, +h, +hd, +f, +layers, +vocab}:
      Con{Tn{"model.embed_tokens.weight", two(vocab, h)},
        layers_tns(layers, h, Nat.mul(kv, Nat.div(h, heads)), f, Con{Tn{"model.norm.weight", one(h)}, Nil{}})}

def shape_items(xs: List<&2, Nat>) -> J.Json:
  match xs:
    case Nil{}: J.JEnd{}
    case Con{+x, t}: J.JItem{J.JNum{Nat.show(x)}, shape_items(t)}

def shape_text(xs: List<&2, Nat>) -> String:
  J.show(J.JArr{shape_items(xs)})

def prod(xs: List<&2, Nat>) -> Nat:
  match xs:
    case Nil{}: 1n
    case Con{+x, t}: Nat.mul(x, prod(t))

def st_pick(ok: Bool, line: String, err: String) -> String:
  match ok:
    case True{}: line
    case False{}: err

# one tensor's line, or its error: dtype, shape and length checked, then 8 + n + its first offset as hi * 2^32 + lo
def st_line(+head: J.Json, +n: Nat, t: Tn) -> String:
  match t:
    case Tn{+name, +shape}:
      +e = J.get(head, name)
      +a = nat_or(J.nat(J.at(J.get(e, "data_offsets"), 0n)))
      +b = nat_or(J.nat(J.at(J.get(e, "data_offsets"), 1n)))
      +off = Nat.add(Nat.add(8n, n), a)
      +big = Nat.mul(65536n, 65536n)
      st_pick(Bool.and(String.eq(J.str(J.get(e, "dtype")), "BF16"),
          Bool.and(String.eq(J.show(J.get(e, "shape")), shape_text(shape)), Nat.is_eq(Nat.sub(b, a), Nat.mul(2n, prod(shape))))),
        Nat.show(Nat.div(off, big)) ++ " " ++ Nat.show(Nat.mod(off, big)) ++ "\n",
        "error: " ++ name ++ " is not BF16 of shape " ++ shape_text(shape) ++ "\n")

def st_lines(+head: J.Json, +n: Nat, ts: List<&2, Tn>) -> String:
  match ts:
    case Nil{}: ""
    case Con{t, rest}: st_line(head, n, t) ++ st_lines(head, n, rest)

def u_pick(c: Bool, +x: U32, +y: U32) -> U32:
  match c:
    case True{}: x
    case False{}: y

# ---- the tokenizer: perm.txt and merges_num.txt ----

# GPT-2's bytes_to_unicode: the printable bytes stand for themselves, the 68 others for 256 + their rank
def b2u(+b: U32) -> U32:
  u_pick(U32.is_lt(b, 33), (b + 256 : U32),
  u_pick(Bool.and(U32.is_le(127, b), U32.is_le(b, 160)), (b + 162 : U32),
  u_pick(U32.is_eq(b, 173), 323, b)))

def byte_str(+b: U32) -> String:
  SCon{Chr{b2u(b)}, SNil{}}

# the vocabulary as a map from token text to id, in one walk of its fields
def vocab_map(fs: J.Json, m: Map<&2, Nat>) -> Map<&2, Nat>:
  match fs:
    case J.JField{k, v, rest}: vocab_map(rest, Map.set(&2, Nat, m, k, nat_or(J.nat(v))))
    case other: m

# the 256 bytes' symbols (byte b -> b)
def sym0(k: Nat, m: Map<&2, Nat>) -> Map<&2, Nat>:
  match k:
    case 0n: m
    case 1n++j: sym0(j, Map.set(&2, Nat, m, byte_str(U32.from_nat(j)), j))

def map_get(m: Map<&2, Nat>, +k: String, +d: Nat) -> Map<&2, Nat> & Nat:
  Map.get(Nat, d, m, k)

def snd(r: Map<&2, Nat> & Nat) -> Nat:
  match r:
    case Tuple{m, x}: x

def fst(r: Map<&2, Nat> & Nat) -> Map<&2, Nat>:
  match r:
    case Tuple{m, x}: m

def sep(+b: Nat) -> String:
  match b:
    case 0n: ""
    case 1n+j: " "

# perm.txt: byte b's model id, 0 when it has none; r is byte b's lookup, k the bytes left
def perm_go(k: Nat, +b: Nat, r: Map<&2, Nat> & Nat, acc: String) -> String:
  match k r:
    case 0n r: String.reverse(acc)
    case 1n+j Tuple{m, +id}:
      perm_go(j, Nat.add(b, 1n), map_get(m, byte_str(U32.from_nat(Nat.add(b, 1n))), 0n), J.put(sep(b) ++ Nat.show(id), acc))

def perm(m: Map<&2, Nat>) -> String:
  perm_go(256n, 0n, map_get(m, byte_str(0), 0n), "") ++ "\n"

# a merge "a b" split at its space; c is the character in hand (sp: whether it is the space), t what follows
type Two is Data:
  Two{a: String, b: String}

def split_go(t: String, sp: Bool, +c: U32, acc: String) -> Two:
  match t sp:
    case t True{}: Two{String.reverse(acc), t}
    case SNil{} False{}: Two{String.reverse(SCon{Chr{c}, acc}), ""}
    case SCon{Chr{+d}, u} False{}: split_go(u, U32.is_eq(d, 32), d, SCon{Chr{c}, acc})

def split(s: String) -> Two:
  match s:
    case SNil{}: Two{"", ""}
    case SCon{Chr{+c}, t}: split_go(t, U32.is_eq(c, 32), c, "")

# merges_num.txt: each rule's two symbols; a token no earlier rule made gets 256 + k. The state: the symbol map, the
# rule's number, the lines so far (reversed), whether a rule named a token that is not a symbol
type MS is Data:
  MS{m: Map<&2, Nat>, k: Nat, acc: String, bad: Bool}

def no_sym() -> Nat:
  999999999n

def set_if(present: Bool, m: Map<&2, Nat>, s: String, +x: Nat) -> Map<&2, Nat>:
  match present:
    case True{}: m
    case False{}: Map.set(&2, Nat, m, s, x)

def mstep4(r: Map<&2, Nat> & Bool, s: String, +sa: Nat, +sb: Nat, +k: Nat, acc: String, +bad: Bool) -> MS:
  match r:
    case Tuple{m, present}:
      MS{set_if(present, m, s, Nat.add(256n, k)), Nat.add(k, 1n),
        J.put(Nat.show(sa) ++ " " ++ Nat.show(sb) ++ "\n", acc),
        Bool.or(bad, Bool.or(Nat.is_eq(sa, no_sym()), Nat.is_eq(sb, no_sym())))}

def mstep3(r: Map<&2, Nat> & Nat, +a: String, +b: String, +sa: Nat, +k: Nat, acc: String, +bad: Bool) -> MS:
  match r:
    case Tuple{m, +sb}: mstep4(Map.has(&2, Nat, m, a ++ b), a ++ b, sa, sb, k, acc, bad)

def mstep2(r: Map<&2, Nat> & Nat, +a: String, +b: String, +k: Nat, acc: String, +bad: Bool) -> MS:
  match r:
    case Tuple{m, +sa}: mstep3(map_get(m, b, no_sym()), a, b, sa, k, acc, bad)

def mstep1(ab: Two, m: Map<&2, Nat>, +k: Nat, acc: String, +bad: Bool) -> MS:
  match ab:
    case Two{+a, +b}: mstep2(map_get(m, a, no_sym()), a, b, k, acc, bad)

def mstep(v: J.Json, st: MS) -> MS:
  match st:
    case MS{m, +k, acc, +bad}: mstep1(split(J.str(v)), m, k, acc, bad)

def merges_go(items: J.Json, st: MS) -> MS:
  match items:
    case J.JItem{v, rest}: merges_go(rest, mstep(v, st))
    case other: st

def merges_text(st: MS) -> String:
  match st:
    case MS{m, k, acc, False{}}: String.reverse(acc)
    case MS{m, k, acc, True{}}: "error: a merge names a token that is not a symbol\n"

def items_of(j: J.Json) -> J.Json:
  match j:
    case J.JArr{items}: items
    case other: J.JEnd{}

def fields_of(j: J.Json) -> J.Json:
  match j:
    case J.JObj{fs}: fs
    case other: J.JEnd{}

# ---- reading and writing ----

def bytes_str(xs: List<&2, U32>, acc: String) -> String:
  match xs:
    case Nil{}: String.reverse(acc)
    case Con{+b, t}: bytes_str(t, SCon{Chr{b}, acc})

# a little-endian number from its bytes, the first one lowest
def le(xs: List<&2, U32>) -> Nat:
  match xs:
    case Nil{}: 0n
    case Con{+b, t}: Nat.add(U32.to_nat(b), Nat.mul(256n, le(t)))

def w_fin(path: String, r: File & Result<&1, &1, U32 & String, Unit>) -> IO(Unit):
  match r:
    case Tuple{f, Done{n}}:
      do IO<Unit>:
        File.close(f)
        IO.print("wrote " ++ path)
    case Tuple{f, Fail{e}}:
      do IO<Unit>:
        File.close(f)
        IO.print("error: could not write " ++ path)

def write(+path: String, text: String) -> IO(Unit):
  do IO<Unit>:
    f : File <- IO.try(File, File.open(path, "w"))
    r : File & Result<&1, &1, U32 & String, Unit> <- File.write(f, text)
    w_fin(path, r)

def text_of(p: File & Result<&1, &1, U32 & String, String>) -> IO(String):
  match p:
    case Tuple{f, Done{s}}:
      do IO<String>:
        File.close(f)
        return s
    case Tuple{f, Fail{e}}:
      do IO<String>:
        File.close(f)
        return ""

def read_text(+path: String) -> IO(String):
  do IO<String>:
    f : File <- IO.try(File, File.open(path, "r"))
    p : File & Result<&1, &1, U32 & String, String> <- File.read(f, 4000000000)
    text_of(p)

def bytes_of(p: File & Result<&1, &1, U32 & String, List<&2, U32>>) -> File & List<&2, U32>:
  match p:
    case Tuple{f, Done{xs}}: Tuple{f, xs}
    case Tuple{f, Fail{e}}: Tuple{f, Nil{}}

def header_fin(r: File & List<&2, U32>) -> IO(String):
  match r:
    case Tuple{f, xs}:
      do IO<String>:
        File.close(f)
        return bytes_str(xs, "")

def header_of(r: File & List<&2, U32>) -> IO(String):
  match r:
    case Tuple{f, xs}:
      do IO<String>:
        h : File & Result<&1, &1, U32 & String, List<&2, U32>> <- File.read_at(f, 8, U32.from_nat(le(xs)))
        header_fin(bytes_of(h))

# the safetensors header: 8 bytes of its length n, then n bytes of JSON
def read_header(+path: String) -> IO(String):
  do IO<String>:
    f : File <- IO.try(File, File.open(path, "r"))
    p : File & Result<&1, &1, U32 & String, List<&2, U32>> <- File.read_at(f, 0, 8)
    header_of(bytes_of(p))

def cfg_w(+errs: String, line: String, +out: String) -> IO(Unit):
  match errs:
    case SNil{}: write(out ++ "/cfg.txt", line)
    case other: IO.print("error: config.json:\n" ++ other)

def run_cfg(+c: J.Json, sz: Sz, +out: String) -> IO(Unit):
  match sz:
    case Sz{+heads, +kv, +h, +hd, f, layers, vocab}:
      cfg_w(cfg_errors(c, heads, kv, h, hd), cfg_line(c, heads, kv, hd), out)

def run(+dir: String, +out: String) -> IO(Unit):
  do IO<Unit>:
    +cs : String <- read_text(dir ++ "/hf/config.json")
    +c : J.Json = J.parse(cs)
    run_cfg(c, sizes(c), out)
    +hs : String <- read_header(dir ++ "/hf/model.safetensors")
    +n : Nat = String.length(hs)
    write(out ++ "/st.txt", st_lines(J.parse(hs), n, tensors(sizes(c))))
    ts : String <- read_text(dir ++ "/hf/tokenizer.json")
    +model : J.Json = J.get(J.parse(ts), "model")
    write(out ++ "/perm.txt", perm(vocab_map(fields_of(J.get(model, "vocab")), MTip{})))
    write(out ++ "/merges_num.txt", merges_text(merges_go(items_of(J.get(model, "merges")), MS{sym0(256n, MTip{}), 0n, "", False{}})))

def usage() -> IO(Unit):
  IO.print("usage: prep <model dir> <out dir>")

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case Con{prog, Con{d, Con{o, Nil{}}}}: run(d, o)
    case _: usage()

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    dispatch(args)

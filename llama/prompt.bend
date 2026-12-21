# bend-ml-llama, the prompt in one pass: the n positions of a prompt go through each layer together, so that every
# weight matrix is read once for all of them (main.bend's forward_pre reads it once per position). Between the
# products the positions sit in arrays (n rows, row-major): each product's band results are turned into rows once, the
# residual sums and SwiGLU run over the whole array, RMSNorm and RoPE row by row with the array loops of main.bend's
# block_gen, and attention reads each position's heads from the rows. Every number is computed by the same operations
# in the same order as position by position: the caches and the last position's logits have the same bits
# (reference/bits.py, reference/test_prompt.py and the generation tests go through this file). Until 2026-12-20 the
# rows were read back as lists for each step; the arrays bring the first token about twice as soon on 4 and 16 threads
# (NOTES).
#
#   import ./main.bend as M
#   import ./prompt.bend as P
#   P.forward_prompt(c, cap, 0n, n, n, {==}, le, model, M.caches(c, M.Cfg.layers(c), cap), ids)   # P.OutP{lg, cs, m}
#
# The product is tensor-array's gemm_t8 (cells of 8) with the weights as its first operand: each row of a weight
# matrix meets every position before the next row is read. It has the bits of the matrix · vector product
# (tensor-array's tests/t8.bend; a product x · y commutes exactly).

import Base
import bend-ml-tensor-array@0.1.20.0/main.bend as TA
import ./main.bend as M

# =====================================================================================================
# Rows of an array as lists
# =====================================================================================================

# continues with an array and the list read from it
def al_then(-R: Type, al: TA.AL, k: Array<F32> -> List<&2, F32> -> R) -> R:
  match al:
    case TA.AL{a, l}:
      k(a, l)

# continues with the two arrays
def p2_then(-R: Type, p: TA.P2, k: Array<F32> -> Array<F32> -> R) -> R:
  match p:
    case TA.P2{a, b}:
      k(a, b)

# continues with an array and its copy
def with2(-R: Type, p: Array<F32> & Array<F32>, k: Array<F32> -> Array<F32> -> R) -> R:
  match p:
    case Tuple{a, b}:
      k(a, b)

# n rows of w zeros
def zeros(+n: Nat, +w: Nat) -> Array<F32>:
  Array.new(F32, TA.cap_depth(Nat.mul(n, w)), 0.0)

# row i of a (rows of w >= 1 numbers, row-major) as a list, and a handed back
def row(+w: Nat, +i: U32, a: Array<F32>) -> TA.AL:
  TA.read_l(Nat.sub(w, 1n), (((i + 1 : U32) * U32.from_nat(w) : U32) - 1 : U32), Nil{}, Array.get(F32, a, (((i + 1 : U32) * U32.from_nat(w) : U32) - 1 : U32)))

# =====================================================================================================
# W · every row of X, over the bands
# =====================================================================================================

# one band's results: rr rows (the band's) by n columns (the positions), row j at j·n
type Leaf is Type:
  Leaf{rr: Nat, out: Array<F32>}

# the bands handed back, and their results in band order
type BM<-r: Nat, -c: Nat> is Type:
  BM{b: TA.Bands<r, c>, outs: List<&1, Leaf>}

def bm_then(-R: Type, -r: Nat, -c: Nat, bm: BM<r, c>, k: TA.Bands<r, c> -> List<&1, Leaf> -> R) -> R:
  match bm:
    case BM{b, outs}:
      k(b, outs)

def bm_g(-r: Nat, -c: Nat, rr: Nat, g: TA.G) -> BM<r, c>:
  match g:
    case TA.G{w, x, out}:
      BM{TA.BLeaf{TA.Mat{w}}, Leaf{rr, out} <> Nil{}}

# a band (rr rows of c numbers) times the n rows of x: out[j·n + i] = row j of the band · row i of x
def bm_mat(-r: Nat, +c: Nat, +rr: Nat, +n: Nat, x: Array<F32>, m: TA.Mat<r, c>) -> BM<r, c>:
  match m:
    case TA.Mat{w}:
      bm_g(r, c, rr, TA.gemm_t8(0n, rr, n, c, U32.from_nat(c), 1, 1, U32.from_nat(c), w, x, Array.new(F32, TA.cap_depth(Nat.mul(rr, n)), 0.0)))

def bm_join(-r: Nat, -c: Nat, p: BM<TA.half(r), c>, q: BM<Nat.sub(r, TA.half(r)), c>) -> BM<r, c>:
  match p q:
    case BM{bx, ox} BM{by, oy}:
      BM{TA.BNode{bx, by}, List.append(&1, Leaf, ox, oy)}

# the two bands of a node run in parallel, one with x and the other with a copy of it (n·c numbers, small next to
# the weights): a band's product owns its operand, so every band needs its own. A fork with two copies in hand (as
# tensor-array's bmv has them for one vector) would make a copy more than it uses at every node
def bmm(+c: Nat, -r: Nat, b: TA.Bands<r, c>, +rr: Nat, -e: {rr == r : Nat}, +n: Nat, x: Array<F32>) -> BM<r, c>:
  match b:
    case TA.BLeaf{m}:
      bm_mat(r, c, rr, n, x, m)
    case TA.BNode{bx, by}:
      with2(BM<r, c>, Array.clone(F32, x), x1 => x2 =>
        p q = bmm(c, TA.half(r), bx, TA.half(rr), TA.eq_half(rr, r, e), n, x1) bmm(c, Nat.sub(r, TA.half(r)), by, Nat.sub(rr, TA.half(rr)), TA.eq_rest(rr, r, e), n, x2)
        bm_join(r, c, p, q))

# W (r x c, in bands) times the n rows of x (n x c): the bands handed back and every band's results
def mm(+r: Nat, +c: Nat, b: TA.Bands<r, c>, +n: Nat, x: Array<F32>) -> BM<r, c>:
  bmm(c, r, b, r, {==}, n, x)

# =====================================================================================================
# A layer over the n positions
# =====================================================================================================

# t + 0 = tT, so t = tT
def end_eq(t: Nat, -tT: Nat, e: {Nat.add(t, 0n) == tT : Nat}) -> {t == tT : Nat}:
  %M.add_zero(t) : {_ == tT : Nat}
  e

# a cache of t positions is a cache of tT positions when t = tT. The count is in the type only (KV.push rebuilds
# the cache at 1 + t the same way), so the proof is asked for and nothing is done with it at run time.
def kv_cast(-cap: Nat, -t: Nat, -tT: Nat, -e: {t == tT : Nat}, kv: M.KV<cap, t>) -> M.KV<cap, tT>:
  match kv:
    case M.KV{ks, vs}:
      M.KV{ks, vs}

# the cache with the positions written, and their attention outputs (n rows of dim numbers)
type AP<-cap: Nat, -t: Nat> is Type:
  AP{kv: M.KV<cap, t>, at: Array<F32>}

def ap_then(-R: Type, -cap: Nat, -t: Nat, ap: AP<cap, t>, k: M.KV<cap, t> -> Array<F32> -> R) -> R:
  match ap:
    case AP{kv, at}:
      k(kv, at)

# =====================================================================================================
# The bands' results as rows, and the per-position steps on arrays
# =====================================================================================================

def aa_b(p: M.AA) -> Array<F32>:
  match p:
    case M.AA{a, b}:
      b

# dst[dj], dst[dj + 1], ... = out[src], out[src + n], ...: one band's column (rr numbers) into a row of dst
def tr_j(k: Nat, +src: U32, +n: U32, +dj: U32, rd: Array<F32> & F32, dst: Array<F32>) -> M.AA:
  match k rd:
    case 0n Tuple{s, v}:
      M.AA{s, dst}
    case 1n+p Tuple{s, +v}:
      tr_j(p, (src + n : U32), n, (dj + 1 : U32), Array.get(F32, s, (src + n : U32)), Array.set(F32, dst, dj, v))

# for each position i: the band's column i into dst's row i, at column ro
def tr_i(k: Nat, +i: U32, +n: U32, +rr: Nat, +r: U32, +ro: U32, p: M.AA) -> M.AA:
  match k p:
    case 0n _:
      p
    case 1n+q M.AA{out, dst}:
      tr_i(q, (i + 1 : U32), n, rr, r, ro, tr_j(rr, i, n, ((i * r : U32) + ro : U32), Array.get(F32, out, i), dst))

def tr_leaves(ls: List<&1, Leaf>, +n: Nat, +r: U32, +ro: U32, dst: Array<F32>) -> Array<F32>:
  match ls:
    case Nil{}:
      dst
    case Con{Leaf{+rr, out}, t}:
      tr_leaves(t, n, r, (ro + U32.from_nat(rr) : U32), aa_b(tr_i(n, 0, U32.from_nat(n), rr, r, ro, M.AA{out, dst})))

# every band's results (rr rows by n positions each, in band order) as n rows of r numbers, row-major
def rows(outs: List<&1, Leaf>, +n: Nat, +r: Nat) -> Array<F32>:
  tr_leaves(outs, n, U32.from_nat(r), 0, zeros(n, r))

# s[j] = x[base + j]^2
def sqo2(+j: U32, rd: Array<F32> & F32, s: Array<F32>) -> M.AA:
  match rd:
    case Tuple{x, +v}:
      M.AA{x, Array.set(F32, s, j, (v * v : F32))}

def sqo(k: Nat, +j: U32, +base: U32, p: M.AA) -> M.AA:
  match k p:
    case 0n _:
      p
    case 1n+q M.AA{x, s}:
      sqo(q, (j + 1 : U32), base, sqo2(j, Array.get(F32, x, (base + j : U32)), s))

# y[base + j] = g[j] * (k * x[base + j])
def nmo3(+dj: U32, +k: F32, +xv: F32, rd: Array<F32> & F32, y: Array<F32>) -> M.AA:
  match rd:
    case Tuple{g, +gv}:
      M.AA{g, Array.set(F32, y, dj, (gv * (k * xv : F32) : F32))}

def nmo2b(gy: M.AA, x: Array<F32>) -> M.AAA:
  match gy:
    case M.AA{g, y}:
      M.AAA{x, g, y}

def nmo2(+j: U32, +base: U32, +k: F32, rd: Array<F32> & F32, g: Array<F32>, y: Array<F32>) -> M.AAA:
  match rd:
    case Tuple{x, +xv}:
      nmo2b(nmo3((base + j : U32), k, xv, Array.get(F32, g, j), y), x)

def nmo(n: Nat, +j: U32, +base: U32, +k: F32, t: M.AAA) -> M.AAA:
  match n t:
    case 0n _:
      t
    case 1n+p M.AAA{x, g, y}:
      nmo(p, (j + 1 : U32), base, k, nmo2(j, base, k, Array.get(F32, x, (base + j : U32)), g, y))

# nrm's row i = rmsnorm of x's row i (main.bend's rmsnorm, its order), for the rows i .. i + left - 1
def norms_a(left: Nat, +c: M.Cfg, +i: U32, t: M.AAA) -> M.AAA:
  match left t:
    case 0n _:
      t
    case 1n+p M.AAA{x, g, nrm}:
      M.AA.then(M.AAA, sqo(M.Cfg.dim(c), 0, (i * U32.from_nat(M.Cfg.dim(c)) : U32), M.AA{x, zeros(1n, M.Cfg.dim(c))}), x2 => s =>
        norms_a(p, c, (i + 1 : U32), nmo(M.Cfg.dim(c), 0, (i * U32.from_nat(M.Cfg.dim(c)) : U32), M.rms_k(c, M.tsum(M.Cfg.dim(c), U32.is_eq(U32.from_nat(M.Cfg.dim(c)), 1), U32.from_nat(M.Cfg.dim(c)), s)), M.AAA{x2, g, nrm})))

def AAA.x(t: M.AAA) -> Array<F32>:
  match t:
    case M.AAA{x, g, y}:
      x

def AAA.y(t: M.AAA) -> Array<F32>:
  match t:
    case M.AAA{x, g, y}:
      y

# n chunks of w numbers read from a starting at base, as lists, and a handed back
type LL is Type:
  LL{a: Array<F32>, ls: List<&2, List<&2, F32>>}

def chso(n: Nat, +w: U32, +wm1: Nat, +base: U32, +b0: U32, acc: List<&2, List<&2, F32>>, al: TA.AL) -> LL:
  match n al:
    case 0n TA.AL{a, l}:
      LL{a, l <> acc}
    case 1n+p TA.AL{a, l}:
      chso(p, w, wm1, (base - w : U32), b0, l <> acc, TA.read_l(wm1, ((base - w : U32) + U32.from_nat(wm1) : U32), Nil{}, Array.get(F32, a, ((base - w : U32) + U32.from_nat(wm1) : U32))))

def chunks_o(+n: Nat, +w: Nat, +b0: U32, a: Array<F32>) -> LL:
  chso(Nat.sub(n, 1n), U32.from_nat(w), Nat.sub(w, 1n), (b0 + U32.from_nat(Nat.mul(Nat.sub(n, 1n), w)) : U32), b0, Nil{}, TA.read_l(Nat.sub(w, 1n), (b0 + U32.from_nat(Nat.sub(Nat.mul(n, w), 1n)) : U32), Nil{}, Array.get(F32, a, (b0 + U32.from_nat(Nat.sub(Nat.mul(n, w), 1n)) : U32))))

def LL.then(-R: Type, p: LL, k: Array<F32> -> List<&2, List<&2, F32>> -> R) -> R:
  match p:
    case LL{a, ls}:
      k(a, ls)

# the three arrays of the positions still to run: queries, keys, values (rows of dim, kvw and kvw)
type QKV is Type:
  QKV{q: Array<F32>, k: Array<F32>, v: Array<F32>}

def QKV.then(-R: Type, p: QKV, k: Array<F32> -> Array<F32> -> Array<F32> -> R) -> R:
  match p:
    case QKV{q, kk, v}:
      k(q, kk, v)

# Position by position, as main.bend's block_gen does it: the queries and keys of position t rotated in place, its
# keys and values pushed into the cache, attention over positions 0..t, the output written to at's row i. The
# key/value heads run one after another (attention's depth 0; NOTES, 2026-11-12). t + left = tT <= cap (e, le) gives
# each push its proof of room and the cache its final index.
def atts(left: Nat, +c: M.Cfg, -cap: Nat, +t: Nat, -tT: Nat, -e: {Nat.add(t, left) == tT : Nat}, -le: {True{} == TA.leb(tT, cap) : Bool}, +i: U32, p: QKV, kv: M.KV<cap, t>, at: Array<F32>) -> AP<cap, tT>:
  match left:
    case 0n:
      AP{kv_cast(cap, t, tT, end_eq(t, tT, e), kv), at}
    case 1n++pp:
      QKV.then(AP<cap, tT>, p, qa => ka => va =>
        M.AA.then(AP<cap, tT>, M.rot_a(M.Cfg.half(c), M.rot_at(c, t)), cs => sn =>
        M.AAA.then(AP<cap, tT>, M.rh(M.Cfg.heads(c), (i * U32.from_nat(M.Cfg.dim(c)) : U32), U32.from_nat(M.Cfg.half(c)), M.Cfg.half(c), M.AAA{qa, cs, sn}), qr => cs => sn =>
        M.AAA.then(AP<cap, tT>, M.rh(M.Cfg.kv(c), (i * U32.from_nat(M.Cfg.kvw(c)) : U32), U32.from_nat(M.Cfg.half(c)), M.Cfg.half(c), M.AAA{ka, cs, sn}), kr => cs => sn =>
        LL.then(AP<cap, tT>, chunks_o(M.Cfg.heads(c), M.Cfg.head(c), (i * U32.from_nat(M.Cfg.dim(c)) : U32), qr), q2 => qs =>
        LL.then(AP<cap, tT>, chunks_o(M.Cfg.kv(c), M.Cfg.head(c), (i * U32.from_nat(M.Cfg.kvw(c)) : U32), kr), k2 => ks =>
        LL.then(AP<cap, tT>, chunks_o(M.Cfg.kv(c), M.Cfg.head(c), (i * U32.from_nat(M.Cfg.kvw(c)) : U32), va), v2 => vs =>
          M.KA.then(AP<cap, tT>, cap, 1n+t, M.attention(c, 0n, cap, t, M.as_heads(qs), M.KV.push(c, cap, t, kv, M.leb_trans(1n+t, tT, cap, M.step_room(t, pp, tT, e), le), ks, vs)), kv2 => a =>
            atts(pp, c, cap, 1n+t, tT, M.step_inv(t, pp, tT, e), le, (i + 1 : U32), QKV{q2, k2, v2}, kv2, TA.fill_list(a, (i * U32.from_nat(M.Cfg.dim(c)) : U32), at))))))))))

# the layer's outputs for the n positions (n rows of dim numbers), its cache grown by them, its weights handed back
type BP<-c: M.Cfg, -cap: Nat, -t: Nat> is Type:
  BP{x: Array<F32>, kv: M.KV<cap, t>, lw: M.LW<c>}

def bp_then(-R: Type, -c: M.Cfg, -cap: Nat, -t: Nat, b: BP<c, cap, t>, k: Array<F32> -> M.KV<cap, t> -> M.LW<c> -> R) -> R:
  match b:
    case BP{x, kv, lw}:
      k(x, kv, lw)

# The layer on the n positions t0 .. t0 + n - 1, whose inputs are x's rows: main.bend's block_gen with each of its
# seven products done once for every position. tT = t0 + n (e) and tT <= cap (le).
def block_p(+c: M.Cfg, lw: M.LW<c>, -cap: Nat, +t0: Nat, +n: Nat, -tT: Nat, -e: {Nat.add(t0, n) == tT : Nat}, -le: {True{} == TA.leb(tT, cap) : Bool}, kv: M.KV<cap, t0>, x: Array<F32>) -> BP<c, cap, tT>:
  match lw:
    case M.LW{+ln1, wq, wk, wv, wo, +ln2, wg, wu, wd}:
      M.AAA.then(BP<c, cap, tT>, norms_a(n, c, 0, M.AAA{x, M.to_a(M.Cfg.dim(c), ln1), zeros(n, M.Cfg.dim(c))}), x1 => g1 => n1 =>
        with2(BP<c, cap, tT>, Array.clone(F32, n1), na => nb =>
          bm_then(BP<c, cap, tT>, M.Cfg.dim(c), M.Cfg.dim(c), mm(M.Cfg.dim(c), M.Cfg.dim(c), wq, n, na), wq2 => qo =>
            with2(BP<c, cap, tT>, Array.clone(F32, nb), nc => nd =>
              bm_then(BP<c, cap, tT>, M.Cfg.kvw(c), M.Cfg.dim(c), mm(M.Cfg.kvw(c), M.Cfg.dim(c), wk, n, nc), wk2 => ko =>
                bm_then(BP<c, cap, tT>, M.Cfg.kvw(c), M.Cfg.dim(c), mm(M.Cfg.kvw(c), M.Cfg.dim(c), wv, n, nd), wv2 => vo =>
                  ap_then(BP<c, cap, tT>, cap, tT, atts(n, c, cap, t0, tT, e, le, 0, QKV{rows(qo, n, M.Cfg.dim(c)), rows(ko, n, M.Cfg.kvw(c)), rows(vo, n, M.Cfg.kvw(c))}, kv, zeros(n, M.Cfg.dim(c))), kv2 => at =>
                    bm_then(BP<c, cap, tT>, M.Cfg.dim(c), M.Cfg.dim(c), mm(M.Cfg.dim(c), M.Cfg.dim(c), wo, n, at), wo2 => ao =>
                      M.AAA.then(BP<c, cap, tT>, norms_a(n, c, 0, M.AAA{M.add_a(Nat.mul(n, M.Cfg.dim(c)), x1, rows(ao, n, M.Cfg.dim(c))), M.to_a(M.Cfg.dim(c), ln2), zeros(n, M.Cfg.dim(c))}), x2 => g2 => n2 =>
                        with2(BP<c, cap, tT>, Array.clone(F32, n2), ne => nf =>
                          bm_then(BP<c, cap, tT>, M.Cfg.ffn(c), M.Cfg.dim(c), mm(M.Cfg.ffn(c), M.Cfg.dim(c), wg, n, ne), wg2 => go =>
                            bm_then(BP<c, cap, tT>, M.Cfg.ffn(c), M.Cfg.dim(c), mm(M.Cfg.ffn(c), M.Cfg.dim(c), wu, n, nf), wu2 => uo =>
                              bm_then(BP<c, cap, tT>, M.Cfg.dim(c), M.Cfg.ffn(c), mm(M.Cfg.dim(c), M.Cfg.ffn(c), wd, n, M.swiglu_a(Nat.mul(n, M.Cfg.ffn(c)), rows(go, n, M.Cfg.ffn(c)), rows(uo, n, M.Cfg.ffn(c)))), wd2 => mo =>
                                BP{M.add_a(Nat.mul(n, M.Cfg.dim(c)), x2, rows(mo, n, M.Cfg.dim(c))), kv2, M.LW{ln1, wq2, wk2, wv2, wo2, ln2, wg2, wu2, wd2}})))))))))))))

# =====================================================================================================
# The model over the prompt
# =====================================================================================================

# the last layer's outputs, the layers and the caches handed back
type RP<-c: M.Cfg, -cap: Nat, -t: Nat> is Type:
  RP{x: Array<F32>, layers: List<&1, M.LW<c>>, cs: List<&1, M.KV<cap, t>>}

def rp_then(-R: Type, -c: M.Cfg, -cap: Nat, -t: Nat, r: RP<c, cap, t>, k: Array<F32> -> List<&1, M.LW<c>> -> List<&1, M.KV<cap, t>> -> R) -> R:
  match r:
    case RP{x, ls, cs}:
      k(x, ls, cs)

# every layer in turn; al and ac collect the layers and the caches already done, newest first
def run_p(+c: M.Cfg, -cap: Nat, +t0: Nat, +n: Nat, -tT: Nat, -e: {Nat.add(t0, n) == tT : Nat}, -le: {True{} == TA.leb(tT, cap) : Bool}, ls: List<&1, M.LW<c>>, cs: List<&1, M.KV<cap, t0>>, al: List<&1, M.LW<c>>, ac: List<&1, M.KV<cap, tT>>, x: Array<F32>) -> RP<c, cap, tT>:
  match ls cs:
    case Con{l, lt} Con{k, kt}:
      bp_then(RP<c, cap, tT>, c, cap, tT, block_p(c, l, cap, t0, n, tT, e, le, k, x), x2 => kv => l2 =>
        run_p(c, cap, t0, n, tT, e, le, lt, kt, l2 <> al, kv <> ac, x2))
    case _ _:
      RP{x, List.reverse(&1, M.LW<c>, al), List.reverse(&1, M.KV<cap, tT>, ac)}

def brow_then(-R: Type, -r: Nat, -c: Nat, br: TA.BRow<r, c>, k: TA.Bands<r, c> -> List<&2, F32> -> R) -> R:
  match br:
    case TA.BRow{b, l}:
      k(b, l)

# the embedding handed back, and x with the embedding row of each id (row i at i·dim)
type EX<-c: M.Cfg> is Type:
  EX{emb: TA.Bands<M.Cfg.vocab(c), M.Cfg.dim(c)>, x: Array<F32>}

def ex_then(-R: Type, -c: M.Cfg, ex: EX<c>, k: TA.Bands<M.Cfg.vocab(c), M.Cfg.dim(c)> -> Array<F32> -> R) -> R:
  match ex:
    case EX{emb, x}:
      k(emb, x)

def embed(ids: List<&2, Nat>, +c: M.Cfg, +i: U32, emb: TA.Bands<M.Cfg.vocab(c), M.Cfg.dim(c)>, x: Array<F32>) -> EX<c>:
  match ids:
    case Nil{}:
      EX{emb, x}
    case Con{id, t}:
      brow_then(EX<c>, M.Cfg.vocab(c), M.Cfg.dim(c), TA.Bands.read_row(M.Cfg.vocab(c), M.Cfg.dim(c), emb, id), emb2 => r =>
        embed(t, c, (i + 1 : U32), emb2, TA.fill_list(r, (i * U32.from_nat(M.Cfg.dim(c)) : U32), x)))

# what a prompt produces: the logits of its last position, the caches grown by its positions, the model handed back
type OutP<-c: M.Cfg, -cap: Nat, -t: Nat> is Type:
  OutP{lg: List<&2, F32>, cs: List<&1, M.KV<cap, t>>, m: M.Model<c>}

# continues with the fields of a prompt's result: logits, caches, model
def OutP.then(-R: Type, -c: M.Cfg, -cap: Nat, -t: Nat, o: OutP<c, cap, t>, k: List<&2, F32> -> List<&1, M.KV<cap, t>> -> M.Model<c> -> R) -> R:
  match o:
    case OutP{lg, cs, m}:
      k(lg, cs, m)

# The n >= 1 tokens ids at positions t0 .. t0 + n - 1, with the caches of positions 0..t0-1 (one per layer) and room
# for cap positions: tT = t0 + n (e) and tT <= cap (le). The final norm and the product by the embedding run on the
# last position only, as main.bend's head_of does them. ids must hold n ids (a shorter list leaves rows of zeros).
def forward_prompt(+c: M.Cfg, -cap: Nat, +t0: Nat, +n: Nat, -tT: Nat, -e: {Nat.add(t0, n) == tT : Nat}, -le: {True{} == TA.leb(tT, cap) : Bool}, m: M.Model<c>, cs: List<&1, M.KV<cap, t0>>, ids: List<&2, Nat>) -> OutP<c, cap, tT>:
  match m:
    case M.Model{d, emb, ls, +lnf}:
      ex_then(OutP<c, cap, tT>, c, embed(ids, c, 0, emb, zeros(n, M.Cfg.dim(c))), emb2 => x =>
        rp_then(OutP<c, cap, tT>, c, cap, tT, run_p(c, cap, t0, n, tT, e, le, ls, cs, Nil{}, Nil{}, x), x2 => ls2 => cs2 =>
          al_then(OutP<c, cap, tT>, row(M.Cfg.dim(c), U32.from_nat(Nat.sub(n, 1n)), x2), x3 => l =>
            M.mv(OutP<c, cap, tT>, M.Cfg.vocab(c), M.Cfg.dim(c), emb2, M.rmsnorm(c, l, lnf), emb3 => lg =>
              OutP{lg, cs2, M.Model{d, emb3, ls2, lnf}}))))

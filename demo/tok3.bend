# The command line of Llama 3's tokenizer (llama/tok3.bend), which reference/test_tok3.py drives against `tokenizers`.
#
#   tok3 <dir> <file>              the ids of each text of the file, one line per text (texts end with a 0 byte)
#   tok3 <dir> --decode <file>     the text of each line of ids of the file, one line per text, each ending with a
#                                  0 byte
#
# dir holds vocab3.txt (reference/prep.py). The tables are built once for every text of the file.
import Base
import ../llama/tok.bend as K
import ../llama/tok3.bend as T

def show_nats(xs: List<&2, Nat>) -> String:
  match xs:
    case Nil{}:
      ""
    case Con{h, Nil{}}:
      Nat.show(h)
    case Con{h, t}:
      Nat.show(h) ++ " " ++ show_nats(t)

# the texts of a file, each ended by a 0 byte (sep: the byte that ends one)
def head_is(bs: List<&2, U32>, +sep: U32) -> Bool:
  match bs:
    case Nil{}:
      False{}
    case Con{+b, t}:
      U32.is_eq(b, sep)

def split_on(bs: List<&2, U32>, +sep: U32, z: Bool, cur: List<&2, U32>) -> List<&2, List<&2, U32>>:
  match bs z:
    case Nil{} _:
      Nil{}
    case Con{b, +t} True{}:
      List.reverse(&2, U32, cur) <> split_on(t, sep, head_is(t, sep), Nil{})
    case Con{+b, +t} False{}:
      split_on(t, sep, head_is(t, sep), b <> cur)

# a list of UTF-8 bytes as a String (a String is a list of code points)
def text_of(+bs: List<&2, U32>) -> String:
  K.decode_bytes(bs)

def enc_all(+tb: T.T3, ts: List<&2, List<&2, U32>>) -> IO(Unit):
  match ts:
    case Nil{}:
      IO.pure(Unit, Unit{})
    case Con{+t, rest}:
      do IO<Unit>:
        IO.print(show_nats(T.encode(tb, text_of(t))))
        enc_all(tb, rest)

def dec_all(+tb: T.T3, ts: List<&2, List<&2, U32>>) -> IO(Unit):
  match ts:
    case Nil{}:
      IO.pure(Unit, Unit{})
    case Con{+t, rest}:
      do IO<Unit>:
        IO.print(T.decode(tb, K.nums(t)) ++ String.from_list([Chr{0}]))
        dec_all(tb, rest)

def run2(dec: Bool, +tb: T.T3, +bs: List<&2, U32>) -> IO(Unit):
  match dec:
    case True{}:
      dec_all(tb, split_on(bs, 10, head_is(bs, 10), Nil{}))
    case False{}:
      enc_all(tb, split_on(bs, 0, head_is(bs, 0), Nil{}))

def run(+dir: String, dec: Bool, +file: String) -> IO(Unit):
  do IO<Unit>:
    tb : T.T3 <- T.load(dir)
    bs : List<&2, U32> <- K.read_bytes(file)
    run2(dec, tb, bs)

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case Con{p, Con{d, Con{f, Con{file, Nil{}}}}}:
      run(d, String.eq(f, "--decode"), file)
    case Con{p, Con{d, Con{file, Nil{}}}}:
      run(d, False{}, file)
    case _:
      IO.print("usage: tok3 <dir> <file>, or tok3 <dir> --decode <file>")


def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    dispatch(args)

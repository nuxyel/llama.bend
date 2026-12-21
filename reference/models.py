"""The models llama.bend runs, each pinned to a revision, and where their files live.

The scripts in reference/ work on the model named by the environment variable MODEL (default smollm2-135m), in
data/<MODEL>/: hf/ (as downloaded), w/ and cfg.txt (what Bend reads), the tokenizer tables, and test/ (what the
oracles write). The Bend programs take that directory as their first argument.
"""
import json, os

MODELS = {
    "smollm2-135m": ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"),  # checked 2026-10-09
    "smollm2-360m": ("HuggingFaceTB/SmolLM2-360M", "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"),  # checked 2026-10-10
    "smollm2-1.7b": ("HuggingFaceTB/SmolLM2-1.7B", "effd688a12921b4cc83e3312b6feb579f70f9c71"),  # checked 2026-10-10
    # the instruct checkpoints: the same three architectures and the same tokenizer.json (sha256 9ca9acdd...), with
    # weights trained to answer in the chat template below (revisions checked 2026-11-01, run here since 2026-11-12)
    "smollm2-135m-instruct": ("HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac"),
    "smollm2-360m-instruct": ("HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951"),
    "smollm2-1.7b-instruct": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "31b70e2e869a7173562077fd711b654946d38674"),
    # Llama 3.2 1B (L8) from the open mirror unsloth/Llama-3.2-1B, since meta-llama/Llama-3.2-1B is gated (Renan's
    # choice, 2026-12-20). The weights are Meta's; the mirror's config.json differs from Meta's (`unsloth_fixed`,
    # NOTES 2026-12-20). Checked 2026-11-11 and 2026-12-20
    "llama3.2-1b": ("unsloth/Llama-3.2-1B", "9535bd9b1d1dea6acafbdc4813b728796aeb28da"),
    # its instruct checkpoint, from the same mirror (checked 2026-12-21): the same tokenizer.json (sha256 6b9e4e7f...),
    # and the chat template of its tokenizer_config.json
    "llama3.2-1b-instruct": ("unsloth/Llama-3.2-1B-Instruct", "5a8abab4a5d6f164389b1079fb721cfab8d7126c"),
}

# each base model's instruct checkpoint. SmolLM2-Instruct's chat template is in tokenizer_config.json at these
# revisions (checked 2026-11-01; the same text in the three), which prep.py does not download: the template below is
# applied with the tokenizer.json in data/<MODEL>/hf, base or instruct (test_chat.py --hub compares it with the Hub's)
INSTRUCT = {m: MODELS[m + "-instruct"] for m in ("smollm2-135m", "smollm2-360m", "smollm2-1.7b")}
CHAT_TEMPLATE = (
    "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}"
    "{{ '<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n' }}"
    "{% endif %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.environ.get("MODEL", "smollm2-135m")
if MODEL not in MODELS:
    raise SystemExit(f"MODEL={MODEL!r}: expected one of {', '.join(MODELS)}")
REPO, REV = MODELS[MODEL]
D = os.path.join(ROOT, "data", MODEL)
HF = os.path.join(D, "hf")
W = os.path.join(D, "w")
T_DIR = os.path.join(D, "test")


def config():
    return json.load(open(os.path.join(HF, "config.json")))


def sizes():
    """hidden size, query heads, key/value heads, head size, layers, vocabulary"""
    c = config()
    heads = c["num_attention_heads"]
    hd = c.get("head_dim") or c["hidden_size"] // heads
    return c["hidden_size"], heads, c["num_key_value_heads"], hd, c["num_hidden_layers"], c["vocab_size"]


def end_of_text():
    """The id of the tokenizer's end-of-text token, which a plain prompt's generation stops after: <|endoftext|> for
    SmolLM2, base and instruct (0), <|end_of_text|> for Llama 3 (128001). An instruct config's eos_token_id names its
    turn's end instead (SmolLM2-Instruct's <|im_end|>, 2), which a plain prompt does not stop at."""
    tok = json.load(open(os.path.join(HF, "tokenizer.json")))
    named = {t["content"]: t["id"] for t in tok["added_tokens"]}
    for name in ("<|end_of_text|>", "<|endoftext|>"):
        if name in named:
            return named[name]
    raise SystemExit("no end-of-text token in tokenizer.json")


# Llama 3.2-Instruct's template writes "Today Date: <date>" into its system message, the day transformers runs it
# (strftime_now). The tests fix it: this date is the template's own when it has no clock, and demo/gen.bend's default
# (GEN_DATE sets another)
CHAT_DATE = "26 Jul 2024"


def llama3():
    """Whether MODEL has Llama 3's tokenizer (its BPE ignores merges), not SmolLM2's"""
    return bool(json.load(open(os.path.join(HF, "tokenizer.json")))["model"].get("ignore_merges"))


def chat_kwargs():
    """apply_chat_template's arguments: SmolLM2's template above, or the model's own (Llama 3.2) on CHAT_DATE"""
    return {"date_string": CHAT_DATE} if llama3() else {"chat_template": CHAT_TEMPLATE}


def turn_end():
    """The id that ends a turn in the template: <|im_end|> (2) for SmolLM2, <|eot_id|> (128009) for Llama 3"""
    return 128009 if llama3() else 2


def chat_stops():
    """The ids a chat answer stops after: the end of text and the end of a turn (and Llama 3's <|eom_id|>, 128008,
    as its generation_config.json)"""
    return [end_of_text(), turn_end()] + ([128008] if llama3() else [])

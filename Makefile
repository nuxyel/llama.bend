# llama.bend: setup and verification shortcuts. Run `make setup`, `make prep` once, then `make check`.
# MODEL picks the model (reference/models.py): `make prep check MODEL=smollm2-360m`.
export BEND_NO_TELEMETRY := 1
export MODEL ?= smollm2-135m
DIR := data/$(MODEL)
export PATH := $(HOME)/.bend/bin:$(HOME)/.elan/bin:$(PATH)
PY := reference/.venv/bin/python
# the files of bend-ml-llama: the entry to publish (package.bend) and what it imports. load.bend (foreign code) and
# gpu.bend (an unsafe primitive of Base) stay outside
PKG := llama/main.bend llama/unicode.bend llama/tok.bend llama/tok3.bend llama/prompt.bend llama/gen.bend llama/package.bend

.PHONY: setup setup-bend fetch prep prep-bend check-prep laws check check-llama3 check-llama3-chat bits bench bench-gpu media lint

setup:            ## install the pinned Bend and Lean if missing, create the Python venv
	scripts/setup.sh

setup-bend:       ## Bend alone, no Lean and no Python: enough for `make fetch` and `make bench`
	scripts/setup.sh --bend-only

fetch:            ## MODEL without Python: prepared/'s small files and model.safetensors at the pinned revision, SHA256 checked (135M: 270 MB down)
	scripts/fetch.sh

prep:             ## download MODEL (pinned revision) and write data/MODEL/ (135M: 270 MB down, under 1 MB written); F32=1: also the F32 copies that bend-ml-llama 0.2.0.0 reads (135M: 540 MB, 1.7B: 6.4 GB)
	$(PY) reference/prep.py

laws:             ## every file of the package checked by bend and again by the kernel proved in Lean (--verdict); tests/bad_*.bend rejected, each with its own error; the package free of foreign code and whole in its entry
	$(PY) scripts/check_rts.py --self-test
	$(PY) scripts/check_rts.py
	! grep -n "@unsafe\|?TODO" llama/*.bend demo/*.bend tests/*.bend
	! grep -n "binary-read\|^import .*load\.bend\|^import \.\./" $(PKG)
	! grep -n "tensor-gpu\|gpu.bend" $(PKG) llama/load.bend tests/*.bend
	for f in $(filter-out llama/package.bend,$(PKG)); do grep -q "^import \./$${f#llama/} as " llama/package.bend || { echo "llama/package.bend does not import $$f: --publish would leave it out"; exit 1; }; done
	for f in $(PKG); do echo "== $$f"; bend $$f && bend $$f --verdict | tee /dev/stderr | tail -1 | grep -qx "ALL PROOFS CHECK" || exit 1; done
	scripts/check_rejected.sh

check: laws       ## the laws, prep (and prepared/ against it), the Bend tokenizer and chat template against `tokenizers`/`transformers`; one layer, the forward and generation against transformers; conversations of three turns, their caches kept, against transformers generating each turn from the whole conversation; the prompt in one pass against position by position; sampling against its Python twin; demo/hello.bend, built from a copy of the package's files alone, against transformers' tokens
	$(PY) reference/prep.py --check
	cmp prepared/$(MODEL)/cfg.txt $(DIR)/cfg.txt && cmp prepared/$(MODEL)/st.txt $(DIR)/w/st.txt
	cmp prepared/tokenizer/merges_num.txt $(DIR)/merges_num.txt && cmp prepared/tokenizer/perm.txt $(DIR)/perm.txt
	mkdir -p .scratch
	bend demo/tok.bend -o .scratch/tok
	$(PY) reference/test_tok.py .scratch/tok
	$(PY) reference/test_detok.py .scratch/tok
	$(PY) reference/test_chat.py .scratch/tok
	[ -f $(DIR)/test/inv_freq.bin ] || $(PY) reference/layer_ref.py
	bend demo/layer_test.bend -o .scratch/layer_test
	$(PY) reference/test_layer.py .scratch/layer_test
	[ -f $(DIR)/test/fwd10_logits.bin ] || $(PY) reference/forward_ref.py
	bend demo/forward.bend -o .scratch/forward
	$(PY) reference/test_forward.py .scratch/forward
	[ -f $(DIR)/test/gen.json ] || $(PY) reference/gen_ref.py
	bend demo/gen.bend -o .scratch/gen
	$(PY) reference/test_gen.py .scratch/gen
	[ -f $(DIR)/test/chat_gen.json ] || $(PY) reference/chat_gen_ref.py
	$(PY) reference/test_chat_gen.py .scratch/gen
	[ -f $(DIR)/test/chat_turns.json ] || $(PY) reference/chat_turns_ref.py
	$(PY) reference/test_chat_turns.py .scratch/gen
	$(PY) reference/test_prompt.py .scratch/gen
	bend demo/sample_test.bend -o .scratch/sample_test
	$(PY) reference/test_sample.py .scratch/sample_test .scratch/gen
	[ -f bench/expected-$(MODEL).txt ] || $(PY) reference/bench_ref.py
	rm -rf .scratch/pkg && mkdir -p .scratch/pkg/llama .scratch/pkg/demo && cp $(PKG) .scratch/pkg/llama && cp demo/hello.bend .scratch/pkg/demo
	bend .scratch/pkg/demo/hello.bend -o .scratch/hello
	$(PY) reference/test_hello.py .scratch/hello
	$(PY) scripts/rts_probe.py .scratch/gen $(DIR) "Once upon a time" 24

check-llama3:     ## Llama 3.2 1B (MODEL=llama3.2-1b, `make prep` first: 2.5 GB down): its tokenizer against `tokenizers` (encode and decode), one layer, the forward and generation from text against transformers, the prompt in one pass against position by position
	$(MAKE) --no-print-directory check-llama3-run MODEL=llama3.2-1b

check-llama3-run:
	mkdir -p .scratch
	bend demo/tok3.bend -o .scratch/tok3
	$(PY) reference/test_tok3.py .scratch/tok3
	[ -f $(DIR)/test/inv_freq.bin ] || $(PY) reference/layer_ref.py
	bend demo/layer_test.bend -o .scratch/layer_test
	$(PY) reference/test_layer.py .scratch/layer_test
	[ -f $(DIR)/test/fwd10_logits.bin ] || $(PY) reference/forward_ref.py
	bend demo/forward.bend -o .scratch/forward
	$(PY) reference/test_forward.py .scratch/forward
	[ -f $(DIR)/test/gen.json ] || $(PY) reference/gen_ref.py
	bend demo/gen.bend -o .scratch/gen
	$(PY) reference/test_gen.py .scratch/gen
	$(PY) reference/test_prompt.py .scratch/gen

check-llama3-chat: ## Llama 3.2 1B Instruct (`make prep MODEL=llama3.2-1b-instruct` first: 2.5 GB down): its chat template with the date, twelve chat prompts and conversations of three turns with their caches kept, against transformers
	$(MAKE) --no-print-directory check-llama3-chat-run MODEL=llama3.2-1b-instruct

check-llama3-chat-run:
	mkdir -p .scratch
	bend demo/gen.bend -o .scratch/gen
	[ -f $(DIR)/test/chat_gen.json ] || $(PY) reference/chat_gen_ref.py
	$(PY) reference/test_chat_gen.py .scratch/gen
	[ -f $(DIR)/test/chat_turns.json ] || $(PY) reference/chat_turns_ref.py
	$(PY) reference/test_chat_turns.py .scratch/gen

bits:             ## forward and gen give the same bits as the saved ones ($(DIR)/test/bits/; `bits.py save` writes them)
	mkdir -p .scratch
	bend demo/forward.bend -o .scratch/forward
	bend demo/gen.bend -o .scratch/gen
	$(PY) reference/bits.py check .scratch/forward .scratch/gen

prep-bend:        ## MODEL's cfg.txt, st.txt, perm.txt and merges_num.txt written by demo/prep.bend, in Bend, into $(DIR)/bend-prep/, no Python
	@mkdir -p .scratch $(DIR)/bend-prep
	bend demo/prep.bend -o .scratch/prep
	.scratch/prep +RTS --threads 1 -RTS $(DIR) $(DIR)/bend-prep

check-prep: prep-bend  ## the Bend prep's four files against prep.py's, byte for byte
	cmp $(DIR)/bend-prep/cfg.txt $(DIR)/cfg.txt && cmp $(DIR)/bend-prep/st.txt $(DIR)/w/st.txt
	cmp $(DIR)/bend-prep/perm.txt $(DIR)/perm.txt && cmp $(DIR)/bend-prep/merges_num.txt $(DIR)/merges_num.txt
	@echo "ok: the Bend prep of $(MODEL) is prep.py's"

bench:            ## one line: ms per token by the program's own clock, failing if the tokens differ from transformers'
	scripts/bench.sh

bench-gpu:        ## make bench with the products on the GPU (demo/gen_gpu.bend, needs CUDA_HOME); GPU=off: its bangs on the CPU
	GPU=$${GPU:-1} scripts/bench.sh

media:            ## regenerate the README images from docs/media/outputs/ and numbers.json (needs node, ffmpeg, Brave)
	scripts/make_media.sh

lint:             ## bend-lint's performance rules over the Bend code: a report, not a gate; measure a finding before taking it
	bunx bend-lint --jobs max

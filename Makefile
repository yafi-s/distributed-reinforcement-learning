PYTHON ?= python
JOBS ?= 1
CXX ?= g++
OUT ?= runs/main
RUN ?= runs
EVIDENCE ?= evidence
REBUILT ?= $(RUN)/rebuilt
REPEAT ?= $(RUN)/refit
MATRIX = $(MAKE) -j1 --no-print-directory RUN=$(REPEAT) OUT=$(REPEAT)/main REBUILT=$(REPEAT)/rebuilt
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export TOKENIZERS_PARALLELISM := false

.PHONY: demo trace case direction test lint sanitize smoke quick reproduce reproduce-grid reproduce-matrix fit score archive families stopping stop-control population precision distortion numbers words wording frozen calibration extension forecast live ddp latency mix wall wall-replay handoff verify paper site site-check

demo:
	$(PYTHON) -m hedge.demo
	$(PYTHON) -m hedge.field

trace:
	$(PYTHON) -m hedge.trace $(EVIDENCE)/live/grid-101-replica.json.gz --group 7 0 --compare $(EVIDENCE)/live/grid-101-uniform.json.gz

case:
	$(PYTHON) -m examples.maze

direction:
	$(PYTHON) -m examples.reversal

test:
	$(PYTHON) -m doctest docs/architecture.md
	$(PYTHON) -m pytest

lint:
	ruff check hedge scripts tests examples setup.py
	ruff format --check hedge scripts tests examples setup.py

sanitize:
	mkdir -p $(RUN)
	$(CXX) -std=c++20 -O1 -Wall -Wextra -Werror -g -fno-omit-frame-pointer -fsanitize=address,undefined native/stress.cpp -o $(RUN)/stress
	$(RUN)/stress

smoke:
	$(PYTHON) -m hedge.study configs/smoke.json $(RUN)/smoke --jobs $(JOBS)
	$(PYTHON) -m hedge.report $(RUN)/smoke-records --archive $(RUN)/smoke
	$(PYTHON) -m hedge.report $(RUN)/smoke-records

quick:
	$(PYTHON) -m hedge.study configs/quick.json $(RUN)/quick --jobs 1
	$(PYTHON) -m hedge.report $(RUN)/quick-records --archive $(RUN)/quick
	$(PYTHON) -m hedge.report $(RUN)/quick-records

reproduce:
	$(PYTHON) -m hedge.study configs/main.json $(RUN)/repro --tasks arithmetic --seeds 101 --arms audit
	$(PYTHON) -m hedge.reproduce $(RUN)/repro --reference $(EVIDENCE)/study --receipt $(RUN)/reproduction.json

reproduce-grid:
	$(PYTHON) -m hedge.study configs/main.json $(RUN)/repro --tasks grid --seeds 111 --arms race
	$(PYTHON) -m hedge.reproduce $(RUN)/repro --reference $(EVIDENCE)/study --task grid --seed 111 --arm race --receipt $(RUN)/reproduction-grid.json

# Only the fixed Qwen measurements used for calibration are reused here.
# Keep the phases serial even if the caller sets make -j. JOBS controls training.
reproduce-matrix:
	+$(MATRIX) fit
	$(PYTHON) -m hedge.check_data $(REPEAT)/main/data --output $(EVIDENCE)/tasks.json
	+$(MATRIX) score archive frozen
	mkdir -p $(REPEAT)/rebuilt/qwen
	test -f $(REPEAT)/rebuilt/qwen/bank.npz || cp $(EVIDENCE)/qwen/bank.npz $(REPEAT)/rebuilt/qwen/
	cmp $(EVIDENCE)/qwen/bank.npz $(REPEAT)/rebuilt/qwen/bank.npz
	+$(MATRIX) calibration extension forecast
	$(PYTHON) -m hedge.rebuild --evidence $(EVIDENCE) --compare $(REPEAT)/rebuilt

fit:
	$(PYTHON) -m hedge.study configs/main.json $(OUT) --jobs $(JOBS) --phase fit

score:
	$(PYTHON) -m hedge.study configs/main.json $(OUT) --jobs $(JOBS) --phase score

archive:
	$(PYTHON) -m hedge.report $(REBUILT)/study --archive $(OUT)
	$(PYTHON) -m hedge.breakdown $(REBUILT)/study --write

population:
	$(PYTHON) -m hedge.population $(REBUILT) --generate --write --root $(OUT)

distortion:
	$(PYTHON) -m hedge.distortion $(REBUILT) --generate --write --models $(OUT)

precision:
	$(PYTHON) -m examples.reversal --records $(REBUILT) --model $(OUT)/grid/101/warm/step-300.npz --write $(REBUILT)/reversal.json
	$(PYTHON) -m hedge.reversals $(REBUILT) --root $(OUT) --measure

families:
	$(PYTHON) -m hedge.families $(REBUILT) --generate --root $(OUT) --jobs $(JOBS)

stopping:
	$(PYTHON) -m hedge.stopping $(REBUILT) --generate --root $(OUT) --jobs $(JOBS)

stop-control:
	$(PYTHON) -m hedge.stop_control $(REBUILT) --fit
	$(PYTHON) -m hedge.stop_control $(REBUILT) --generate --root $(OUT) --jobs $(JOBS)

numbers:
	$(PYTHON) -m hedge.number_train $(RUN)/number-cache $(REBUILT)/numbers --jobs $(JOBS)
	$(PYTHON) -m hedge.numbers $(REBUILT)/numbers --write
	$(PYTHON) -m hedge.number_controls $(REBUILT)/numbers --cache $(RUN)/number-cache

words:
	$(PYTHON) -m hedge.number_train $(RUN)/word-cache $(REBUILT)/words --config configs/words.json --jobs $(JOBS)
	$(PYTHON) -m hedge.numbers $(REBUILT)/words --config configs/words.json --write
	$(PYTHON) -m hedge.number_controls $(REBUILT)/words --cache $(RUN)/word-cache

wording:
	$(PYTHON) -m hedge.number_controls $(REBUILT) --wording

frozen:
	$(PYTHON) -m hedge.diagnostic $(OUT) $(REBUILT)/frozen
	$(PYTHON) -m hedge.geometry $(REBUILT)/frozen --write

calibration:
	$(PYTHON) -m hedge.calibration $(REBUILT) --write

extension:
	$(PYTHON) -m hedge.extension $(REBUILT) --train --archive --root $(OUT) --out $(RUN)/extension --jobs $(JOBS)

forecast:
	$(PYTHON) -m hedge.forecast $(REBUILT) --write
	$(PYTHON) -m hedge.extension $(REBUILT) --train --archive --config configs/forecast.json --root $(OUT) --out $(RUN)/forecast --jobs $(JOBS)

live:
	$(PYTHON) -m hedge.live_study $(REBUILT)/live --produce --retrace --root $(OUT) --raw $(RUN)/live

ddp:
	$(PYTHON) -m hedge.ddp $(REBUILT) --measure --root $(OUT)

latency:
	$(PYTHON) -m hedge.bench $(REBUILT)/latency --measure --root $(OUT)

mix:
	$(PYTHON) -m hedge.mix $(REBUILT)/mix --latency $(REBUILT)/latency --predict
	$(PYTHON) -m hedge.mix $(REBUILT)/mix --latency $(REBUILT)/latency --root $(OUT) --measure

wall:
	$(PYTHON) -m hedge.wall $(REBUILT)/wall --measure --latency $(REBUILT)/latency --root $(OUT)

wall-replay:
	$(PYTHON) -m hedge.wall_replay $(REBUILT)/wall --root $(OUT) --jobs $(JOBS) --write

handoff:
	$(PYTHON) -m hedge.transfer $(REBUILT)/handoff --measure --root $(OUT)

verify:
	$(PYTHON) -m hedge.verify $(EVIDENCE)
	$(PYTHON) -m scripts.weights --check-catalog --evidence $(EVIDENCE)
	$(PYTHON) -m scripts.qa_kit --records $(EVIDENCE)/qa --examples
	$(PYTHON) -m scripts.qa_tail --records $(EVIDENCE)/qa

.PHONY: qa-paper
qa-paper:
	$(PYTHON) -m scripts.qa_graphics
	$(PYTHON) -m scripts.qa_paper

paper: qa-paper
	$(PYTHON) -m scripts.figures
	cd paper && latexmk -pdf -halt-on-error -interaction=nonstopmode main.tex brief.tex

site:
	$(PYTHON) -m scripts.site

site-check:
	$(PYTHON) -m scripts.site --check
	node web/check.cjs docs/index.html

# The pinned optional Transformers stack is shared with the Qwen experiments.
QA_SOURCE ?= $(RUN)/qa-source
QA_CHECKPOINT_EVERY ?= 16
QA_OUT ?= $(RUN)/qa
QA_QUICK ?= $(RUN)/qa-check
QA_REFIT ?= $(RUN)/qa-refit
QA_SUBSET = --seeds 701 --arms uniform
QA_SHARDS = --shards 0 71 142
export RAYON_NUM_THREADS := 1

.PHONY: qa-fetch qa-pilot qa-quick qa-fit qa-score qa-verify qa-reproduce

qa-fetch:
	$(PYTHON) -m hedge.qa.data $(QA_SOURCE) --download

qa-pilot:
	mkdir -p $(QA_OUT)/pilot
	cp $(QA_SOURCE)/bank/index.json $(QA_OUT)/pilot/index.json
	$(PYTHON) -m hedge.qa.enrollment $(QA_SOURCE) --write $(QA_OUT)/enrollment.json
	cmp $(EVIDENCE)/qa/enrollment.json $(QA_OUT)/enrollment.json
	$(PYTHON) -m hedge.qa.parity $(QA_SOURCE) $(QA_OUT)/pilot/parity.json
	set -e; for seed in 601 602 603; do $(PYTHON) -m hedge.qa.pilot $(QA_SOURCE) $$seed $(QA_OUT)/pilot/$$seed.json; done
	$(PYTHON) -m hedge.qa.plan $(QA_OUT)/pilot $(QA_OUT)/protocol.json
	cmp configs/qa.json $(QA_OUT)/protocol.json

qa-quick:
	$(PYTHON) -m hedge.qa.train $(QA_SOURCE) $(QA_QUICK) --config configs/qa-check.json
	$(PYTHON) -m hedge.qa.evaluate $(QA_SOURCE) $(QA_QUICK) --config configs/qa-check.json
	$(PYTHON) -m hedge.qa.report $(QA_QUICK) --check-smoke $(QA_SOURCE) --with-weights
	$(PYTHON) -m hedge.qa.compare $(QA_QUICK) --config configs/qa-check.json --reference $(EVIDENCE)/qa/check

qa-fit:
	$(PYTHON) -m hedge.qa.train $(QA_SOURCE) $(QA_OUT) --jobs $(JOBS) --checkpoint-every $(QA_CHECKPOINT_EVERY)

qa-score:
	$(PYTHON) -m hedge.qa.evaluate $(QA_SOURCE) $(QA_OUT) --jobs $(JOBS)

qa-verify: qa-stream-verify
	$(PYTHON) -m hedge.qa.report $(EVIDENCE)/qa
	$(PYTHON) -m hedge.qa.order $(EVIDENCE)/qa
	$(PYTHON) -m scripts.qa_kit --records $(EVIDENCE)/qa --examples
	$(PYTHON) -m scripts.qa_tail --records $(EVIDENCE)/qa

qa-reproduce:
	$(PYTHON) -m hedge.qa.train $(QA_SOURCE) $(QA_REFIT) $(QA_SUBSET)
	$(PYTHON) -m hedge.qa.evaluate $(QA_SOURCE) $(QA_REFIT) $(QA_SUBSET) $(QA_SHARDS)
	$(PYTHON) -m hedge.qa.compare $(QA_REFIT) --reference $(EVIDENCE)/qa $(QA_SUBSET) $(QA_SHARDS)

.PHONY: qa-case qa-traces
qa-traces:
	$(PYTHON) -m hedge.qa.report $(EVIDENCE)/qa --training-only
	$(PYTHON) -m scripts.qa_kit --records $(EVIDENCE)/qa --examples

qa-case:
	$(PYTHON) -m examples.qa --folder $(EVIDENCE)/qa/check --config configs/qa-check.json --seed 671 --row 1

.PHONY: qa-years
qa-years:
	$(PYTHON) -m hedge.qa.years $(QA_SOURCE) $(QA_OUT) --score $(QA_OUT)

QA_TIMINGS ?= $(RUN)/qa-timings
QA_CORE ?=

.PHONY: qa-timings
qa-timings:
	mkdir -p $(QA_TIMINGS)
	$(PYTHON) -m hedge.qa.benchmark $(QA_SOURCE) $(QA_TIMINGS)/prefix.json $(QA_CORE)
	$(PYTHON) -m hedge.qa.cancellation $(QA_SOURCE) $(QA_TIMINGS)/cancellation.json.gz $(QA_CORE)
	$(PYTHON) -m hedge.qa.timings $(QA_TIMINGS) --write

QA_STREAM ?= $(QA_OUT)/stream
QA_STREAM_QUICK ?= $(RUN)/qa-stream-check

.PHONY: qa-stream-quick qa-stream-fit qa-stream-score qa-stream-verify

qa-stream-quick:
	$(PYTHON) -m hedge.qa.train $(QA_SOURCE) $(QA_STREAM_QUICK) --config configs/qa-stream-check.json
	$(PYTHON) -m hedge.qa.evaluate $(QA_SOURCE) $(QA_STREAM_QUICK) --config configs/qa-stream-check.json
	$(PYTHON) -m hedge.qa.stream_report $(QA_STREAM_QUICK) --reference $(EVIDENCE)/qa --smoke --with-weights --write
	$(PYTHON) -m hedge.qa.compare $(QA_STREAM_QUICK) --reference $(EVIDENCE)/qa/stream-check --config configs/qa-stream-check.json

qa-stream-fit:
	$(PYTHON) -m hedge.qa.train $(QA_SOURCE) $(QA_STREAM) --config configs/qa-stream.json --jobs $(JOBS) --checkpoint-every $(QA_CHECKPOINT_EVERY)

qa-stream-score:
	$(PYTHON) -m hedge.qa.evaluate $(QA_SOURCE) $(QA_STREAM) --config configs/qa-stream.json --jobs $(JOBS)

qa-stream-verify:
	$(PYTHON) -m hedge.qa.stream_report $(EVIDENCE)/qa/stream-check --reference $(EVIDENCE)/qa --smoke

.PHONY: qa-order
qa-order:
	$(PYTHON) -m hedge.qa.order $(QA_OUT) --generate $(QA_SOURCE) --write

.PHONY: qa-shift
qa-shift:
	$(PYTHON) -m hedge.qa.shift --generate $(QA_SOURCE) --output $(QA_OUT)/shift --jobs $(JOBS) --write

.PHONY: qa-rates qa-rate-fit qa-rate-score

QA_RATES ?= $(QA_OUT)/rates

qa-rates:
	+$(MAKE) --no-print-directory qa-rate-fit
	+$(MAKE) --no-print-directory qa-rate-score
	$(PYTHON) -m hedge.qa.rates $(QA_RATES) --reference $(EVIDENCE)/qa --write --with-weights

qa-rate-fit:
	set -e; for name in chosen lower; do \
	    mkdir -p $(QA_RATES)/$$name; \
	    $(PYTHON) -m hedge.qa.enrollment $(QA_SOURCE) --config configs/qa-rate-$$name.json --write $(QA_RATES)/$$name/enrollment.json; \
	    cmp $(QA_RATES)/$$name/enrollment.json $(EVIDENCE)/qa/rates/$$name/enrollment.json; \
	done
	$(PYTHON) -m hedge.qa.train $(QA_SOURCE) $(QA_RATES)/chosen --config configs/qa-rate-chosen.json --jobs $(JOBS) --paired-rate $(QA_RATES)/lower configs/qa-rate-lower.json --checkpoint-every $(QA_CHECKPOINT_EVERY)

qa-rate-score:
	set -e; for name in chosen lower; do \
	    $(PYTHON) -m hedge.qa.evaluate $(QA_SOURCE) $(QA_RATES)/$$name --config configs/qa-rate-$$name.json --jobs $(JOBS); \
	done

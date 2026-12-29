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

paper:
	$(PYTHON) -m scripts.figures
	cd paper && latexmk -pdf -halt-on-error -interaction=nonstopmode main.tex brief.tex

site:
	$(PYTHON) -m scripts.site

site-check:
	$(PYTHON) -m scripts.site --check
	node web/check.cjs docs/index.html

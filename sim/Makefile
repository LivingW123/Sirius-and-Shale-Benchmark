# sim/Makefile — full pipeline from build to plots.
# Run under Linux or WSL (requires g++, make, python3).
#
# Targets:
#   make build          compile both simulators (Shale + Sirius/htsim)
#   make dev            full dev pipeline: build → run → parse → check → plot
#   make run-dev        run the 54-run dev matrix (needs build first)
#   make parse          parse raw outputs → canonical .npy + runs.csv
#   make check          Phase 5 sanity checks (C1–C6)
#   make plot           generate comparison figures
#   make emit-scripts   write per-run bash scripts for full-scale runs
#   make clean          remove build artifacts and run results

PYTHON    := python3
SIM_DIR   := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
ROOT      := $(SIM_DIR)..
PROFILE   := dev

SHALE_BIN  := $(SIM_DIR)shale-simulator/sim
SIRIUS_BIN := $(SIM_DIR)opera-sim/src/sirius/htsim_sirius
HTSIM_LIB  := $(SIM_DIR)opera-sim/src/opera/libhtsim.a

# ── build ──────────────────────────────────────────────────────────────────

.PHONY: build
build: $(SHALE_BIN) $(SIRIUS_BIN)

$(SHALE_BIN):
	$(MAKE) -C $(SIM_DIR)shale-simulator

$(HTSIM_LIB):
	$(MAKE) -C $(SIM_DIR)opera-sim/src/opera lib -j$$(nproc 2>/dev/null || echo 4)

$(SIRIUS_BIN): $(HTSIM_LIB)
	$(MAKE) -C $(SIM_DIR)opera-sim/src/sirius

# ── run ────────────────────────────────────────────────────────────────────

RESULTS := $(SIM_DIR)results/$(PROFILE)

.PHONY: run-dev
run-dev: build
	cd $(ROOT) && $(PYTHON) $(SIM_DIR)run_matrix.py \
	    --profile $(PROFILE) \
	    --shale-bin  $(SHALE_BIN) \
	    --sirius-bin $(SIRIUS_BIN) \
	    --results    $(SIM_DIR)results

# ── parse ──────────────────────────────────────────────────────────────────

.PHONY: parse
parse:
	cd $(ROOT) && $(PYTHON) $(SIM_DIR)parse_outputs.py \
	    --profile $(PROFILE) \
	    --results $(SIM_DIR)results

# ── phase 5: check + plot ──────────────────────────────────────────────────

.PHONY: check
check:
	cd $(ROOT) && $(PYTHON) $(SIM_DIR)sanity_checks.py \
	    --profile $(PROFILE) \
	    --results $(SIM_DIR)results

.PHONY: plot
plot:
	cd $(ROOT) && $(PYTHON) $(SIM_DIR)plot_compare.py \
	    --profile $(PROFILE) \
	    --results $(SIM_DIR)results

# ── combined dev pipeline ──────────────────────────────────────────────────

.PHONY: dev
dev: run-dev parse check plot
	@echo "Dev pipeline complete. Figures: $(RESULTS)/figures/"

# ── full-scale job emission ────────────────────────────────────────────────

.PHONY: emit-scripts
emit-scripts: build
	cd $(ROOT) && $(PYTHON) $(SIM_DIR)run_matrix.py \
	    --profile full \
	    --emit-scripts \
	    --shale-bin  $(SHALE_BIN) \
	    --sirius-bin $(SIRIUS_BIN) \
	    --results    $(SIM_DIR)results
	@echo "Job scripts written to $(SIM_DIR)results/full/jobs/"

# ── clean ──────────────────────────────────────────────────────────────────

.PHONY: clean
clean:
	$(MAKE) -C $(SIM_DIR)shale-simulator clean
	$(MAKE) -C $(SIM_DIR)opera-sim/src/opera clean
	$(MAKE) -C $(SIM_DIR)opera-sim/src/sirius clean
	rm -rf $(SIM_DIR)results/dev $(SIM_DIR)results/full

# Makefile for Vecstolite

BUILD_FLAGS ?=
SHARDS ?= shards
CRYSTAL ?= crystal
environment ?= dev

.DEFAULT_GOAL := help

.PHONY: help deplibs deplibs-production deps test lint format format-check \
	check build release docs bench-build bench-build-16k clean wipe run

# Show available targets (mirrors `ops` action list)
help:
	@echo "Available targets:"
	@echo "  help                   Show this help message"
	@echo "  deps                   Bootstrap dependencies (shards + ameba)"
	@echo "  test                   Run all specs, in random order"
	@echo "  lint                   Run Crystal source linter (ameba)"
	@echo "  format                 Format Crystal sources"
	@echo "  format-check           Fail if any Crystal source is unformatted"
	@echo "  check                  Run specs, debug build and linter"
	@echo "  build                  Build every target for debugging, into bin/debug/"
	@echo "  release                Build every target for release, into bin/release/"
	@echo "  docs                   Generate API docs in docs/ (not committed)"
	@echo "  bench-build            Build the benchmark, into bin/release/"
	@echo "  bench-build-16k        Build the benchmark with 16 KB pages"
	@echo "  clean                  Clear prior builds"
	@echo "  wipe                   Clear build caches and prior builds"
	@echo "  run                    Compile and run the source file"

# Support loading encrypted environment vars using `ejson` for commands
# that need API keys
define load_secrets
	if [ -f "config/$(environment)/secrets.ejson" ]; then \
		eval "$$(ejson d config/$(environment)/secrets.ejson | jq -r '.environment | to_entries[] | "export \(.key)=\(.value | @sh)"')"; \
		fi
endef

deplibs:
	$(SHARDS) check || $(SHARDS) install

deplibs-production:
	$(SHARDS) --production check || $(SHARDS) --production install

bin/ameba: | deplibs
	@mkdir -p bin
	$(CRYSTAL) build -o bin/ameba lib/ameba/bin/ameba.cr

# Bootstrap dependencies (ops custom deps; useful where `ops` is unavailable)
deps: bin/ameba

# Run all specs, in random order
test:
	$(CRYSTAL) spec -Dtest --order=random $(ARGS)

# Run Crystal source linter (ameba)
lint: bin/ameba
	bin/ameba src/ samples/ $(ARGS)

# Format Crystal sources
format:
	$(CRYSTAL) tool format src/ spec/ samples/ $(ARGS)

# Fail if any Crystal source is unformatted
format-check:
	$(CRYSTAL) tool format --check src/ spec/ samples/

# Run specs, debug build and linter
check: test build lint

# Build every target for debugging
build:
	@mkdir -p bin/debug
	SHARDS_BIN_PATH=bin/debug $(SHARDS) build --debug $(BUILD_FLAGS)

# Build every target for release
release:
	@mkdir -p bin/release
	SHARDS_BIN_PATH=bin/release $(SHARDS) --production build --release $(BUILD_FLAGS)

# Generate API docs in docs/, which is git-ignored
docs:
	$(CRYSTAL) docs -o docs src/vecstolite.cr $(ARGS)

# Build the benchmark
bench-build:
	@mkdir -p bin/release
	$(CRYSTAL) build --release $(BUILD_FLAGS) samples/benchmark.cr -o bin/release/benchmark

# Build the benchmark with 16 KB pages
bench-build-16k:
	@mkdir -p bin/release
	VECSTOLITE_PAGE_SIZE=16384 $(CRYSTAL) build --release $(BUILD_FLAGS) samples/benchmark.cr -o bin/release/benchmark-16k

# Clear prior builds, keeping bin/ameba
clean:
	rm -rf bin/debug bin/release

# Clear build caches and prior builds
wipe: clean
	$(CRYSTAL) clear_cache

run: deplibs
	@$(load_secrets); $(CRYSTAL) run $(ARGS)

# Lab 3 - SIMD programming with AVX2: reference solutions
#
#   make                 build all the solutions into build/
#   make run             build and run all of them
#   make run-kernel      build and run one of them
#   make clean           remove build/
#
# These programs are written for the MyDocker server of the course (g++ 16,
# options -O2 -mavx2 -mfma -fno-tree-vectorize). They need an Intel or AMD
# processor with the AVX2 and FMA instructions and GNU g++: they read the
# name of the processor and measure its frequency with x86 instructions, so
# they do not compile for another processor (an Apple M-series one, for
# example). kernel uses 90 MB of memory and runs for about thirty seconds.
#
# The compiler is the most recent GNU g++ found on the machine; override with
# make CXX=g++-16  if needed. (":=" rather than "?=", because make has a
# built-in default for CXX that "?=" would not override.)

CXX      := $(shell command -v g++-16 || command -v g++-15 || command -v g++-14 || echo g++)
CXXFLAGS ?= -O2 -mavx2 -mfma -fno-tree-vectorize -Wall
BUILD    := build

# in the order of the exercises
PROGRAMS := copy count kernel

all: $(addprefix $(BUILD)/,$(PROGRAMS))

$(BUILD)/%: %.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD):
	mkdir -p $(BUILD)

run: $(addprefix run-,$(PROGRAMS))

run-%: $(BUILD)/%
	@echo "=== $* ==="
	@./$<
	@echo

clean:
	rm -rf $(BUILD)

.PHONY: all run clean

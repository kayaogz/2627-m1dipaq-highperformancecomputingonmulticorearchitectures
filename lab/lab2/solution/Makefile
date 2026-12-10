# Lab 2 - Memory optimizations: reference solutions
#
#   make                 build all the solutions into build/
#   make run             build and run all of them
#   make run-tiled       build and run one of them
#   make run-tiled-fma   tiled.cpp compiled with -mfma (exercise 3(f))
#   make clean           remove build/
#
# These programs are written for the MyDocker server of the course (g++ 16,
# options -O2 -fno-tree-vectorize). They need an Intel or AMD processor and
# GNU g++: they read the name of the processor and measure its frequency with
# x86 instructions, so they do not compile for another processor (an Apple
# M-series one, for example). They use up to 400 MB of memory; matmul runs
# for about twenty seconds and tiled for about forty seconds.
#
# The compiler is the most recent GNU g++ found on the machine; override with
# make CXX=g++-16  if needed. (":=" rather than "?=", because make has a
# built-in default for CXX that "?=" would not override.)

CXX      := $(shell command -v g++-16 || command -v g++-15 || command -v g++-14 || echo g++)
CXXFLAGS ?= -O2 -fno-tree-vectorize -Wall
BUILD    := build

# in the order of the exercises (exercise 1 runs stairs, a provided program)
PROGRAMS := stairs matmul tiled tiled-fma

all: $(addprefix $(BUILD)/,$(PROGRAMS))

$(BUILD)/%: %.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

# exercise 3(f): the same program, with the FMA instruction
$(BUILD)/tiled-fma: tiled.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -mfma $< -o $@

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

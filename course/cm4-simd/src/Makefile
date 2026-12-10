# Session 5 - SIMD programming with AVX2: the example programs of the lecture
#
#   make                 build the examples into build/
#   make run             build and run them all
#   make run-03-dot      build and run one of them
#   make clean           remove build/
#
# These programs are written for the MyDocker server of the course (g++ 16).
# They need an Intel or AMD processor with the AVX2 and FMA instructions and
# GNU g++: they read the name of the processor and measure its frequency with
# x86 instructions, so they do not compile for another processor (an Apple
# M-series one, for example). 04-dot-fma uses 240 MB of memory.
#
# The options: -O2 -mavx2 -fno-tree-vectorize, and -mfma for the program
# that uses the FMA instruction.
#
# The compiler is the most recent GNU g++ found on the machine; override with
# make CXX=g++-16  if needed. (":=" rather than "?=", because make has a
# built-in default for CXX that "?=" would not override.)

CXX      := $(shell command -v g++-16 || command -v g++-15 || command -v g++-14 || echo g++)
CXXFLAGS ?= -O2 -mavx2 -fno-tree-vectorize -Wall
BUILD    := build

# the programs that the slides show, with their numbers
PROGRAMS := 01-vecadd 02-vecadd-loop 03-dot 04-dot-fma 06-masks 07-shuffles
# the program that uses the FMA instruction
FMA      := 04-dot-fma

all: $(addprefix $(BUILD)/,$(PROGRAMS))

$(BUILD)/%: %.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(if $(filter $*,$(FMA)),-mfma) $< -o $@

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

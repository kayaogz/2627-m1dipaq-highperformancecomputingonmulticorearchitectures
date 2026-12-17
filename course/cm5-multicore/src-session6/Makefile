# Session 6 - Multicore programming with OpenMP: the example programs of the slides
#
#   make                 build all the examples into build/
#   make run             build and run all of them, in the order of the slides
#   make run-01-hello    build and run one of them (run-01-hello, run-02-hello-ids,
#                        ..., run-28-schedule: the numbers follow the slides)
#   make schedules       run 28-schedule under five schedules
#   make clean           remove build/
#
# The compiler is the most recent GNU g++ found on the machine (on macOS,
# the Homebrew one, since Apple's g++ is clang++ without OpenMP); override
# with  make CXX=g++-16  if needed. (":=" rather than "?=", because make has a
# built-in default for CXX, "c++" on macOS, that "?=" would not override.)

CXX      := $(shell command -v g++-16 || command -v g++-15 || command -v g++-14 || echo g++)
CXXFLAGS ?= -O2 -fopenmp -Wall
BUILD    := build

# numbered in the order of the slides
PROGRAMS := 01-hello 02-hello-ids 03-variables 04-bcast 05-nine-seq \
            06-nine-redundant 07-nine-thid 08-nine-sections 09-nine-single \
            10-nine-master \
            11-private 12-firstprivate 13-default-none 14-threadprivate \
            15-race 16-race-fixed 17-atomic 18-atomic-merge 19-critical \
            20-reduction \
            21-axpy-sections 22-axpy-thid 23-axpy-for 24-axpy-parallel-for \
            25-lastprivate 26-dot 27-collapse 28-schedule

all: $(addprefix $(BUILD)/,$(PROGRAMS))

# The two race examples are compiled without optimization, so that
# "n = n + 1" is executed as written (load, add, store) at every iteration;
# with -O2 the compiler counts in a register and stores once per thread,
# and the race shows up as whole blocks lost, or not at all.
$(BUILD)/15-race $(BUILD)/16-race-fixed: CXXFLAGS := -O0 -fopenmp -Wall

# 11-private prints a private copy before giving it a value, on purpose:
# without optimization we see what the memory held, and the compiler is not
# asked to warn about it.
$(BUILD)/11-private: CXXFLAGS := -O0 -fopenmp -Wall -Wno-uninitialized

# 10-nine-master uses the directive master, whose name is deprecated since
# OpenMP 5.1 (it is now called masked): g++ 16 says so in a warning, which
# this option turns off.
$(BUILD)/10-nine-master: CXXFLAGS := -O2 -fopenmp -Wall -Wno-deprecated-openmp

$(BUILD)/%: %.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD):
	mkdir -p $(BUILD)

run: $(addprefix run-,$(PROGRAMS))

run-%: $(BUILD)/%
	@echo "=== $* ==="
	@./$<
	@echo

# 28-schedule has schedule(runtime): the schedule is chosen when we run it
schedules: $(BUILD)/28-schedule
	@for s in static static,1 static,2 dynamic,1 dynamic,2 guided; do \
	  echo "OMP_SCHEDULE=$$s"; OMP_SCHEDULE=$$s ./$<; done

clean:
	rm -rf $(BUILD)

.PHONY: all run schedules clean

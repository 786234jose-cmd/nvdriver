# Makefile for Tesla M40 (GM200, sm_52) standalone test programs.
#
# NOTE: These CUDA programs CANNOT be compiled or run on this Mac (no nvcc / no GPU).
# Build on the Linux tower with a CUDA toolkit that still supports sm_52 (Maxwell).

NVCC      ?= nvcc
ARCH      ?= sm_52
NVCCFLAGS ?= -O2 -std=c++17 -arch=$(ARCH) -Xcompiler "-Wall -Wextra -Wshadow"

BINS := cuda_memcheck cuda_bw_bench cuda_launch_latency cuda_graph_latency

.PHONY: all clean check-shell

all: $(BINS)

cuda_memcheck: cuda_memcheck.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

cuda_bw_bench: cuda_bw_bench.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

cuda_launch_latency: cuda_launch_latency.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

cuda_graph_latency: cuda_graph_latency.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

check-shell:
	bash -n m40_repeat_test.sh
	bash m40_repeat_test.sh --dry-run

clean:
	rm -f $(BINS)

# Makefile for Tesla M40 (GM200, sm_52) standalone test programs.
#
# Needs a CUDA toolkit that still supports sm_52 (Maxwell), for example 12.4.

NVCC      ?= nvcc
ARCH      ?= sm_52
NVCCFLAGS ?= -O2 -std=c++17 -arch=$(ARCH) -Xcompiler "-Wall -Wextra -Wshadow"

BINS := cuda_memcheck cuda_bw_bench cuda_launch_latency cuda_graph_latency fma_diag cuda_alu_check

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

fma_diag: fma_diag.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

cuda_alu_check: cuda_alu_check.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

check-shell:
	bash -n m40_repeat_test.sh
	bash m40_repeat_test.sh --dry-run

clean:
	rm -f $(BINS)

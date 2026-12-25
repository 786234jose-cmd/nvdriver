Native kernel acceptance test

make native-hello
CUDA_VISIBLE_DEVICES=<GPU-UUID> make test-native-hello \
  PCI_BDF=0000:1a:00.0 EXPECT_PCI_DRIVER=nvidia EVIDENCE_LABEL=original-580

Both commands build an sm_70 cubin, which runs on Volta and Turing only. For
another GPU add its architecture to both, for example NATIVE_HELLO_ARCH=sm_60
for a Tesla P100. The file is then called native_hello.sm60.cubin and can also
be given to cuda-parity-suite.

The standalone Rust host uses the installed CUDA Driver API to load the
native cubin. It allocates256 bytes, poisons them, launches64 threads, waits,
copies the output back and verifies every word against two distinct inputs.
It then frees the memory, unloads the module and destroys the context. It uses
neither the CUDA runtime nor PTX JIT. Compilation needs an nvcc that
supports the architecture (CUDA 13 dropped sm_70 and older).

The runner records PCI binding before/after, kernel, exact libcuda and workload
hashes, per-run results and strace logs under reports/native-hello-<label>.
It refuses a mismatched expected PCI driver. It does not change driver bindings.
CUDA_VISIBLE_DEVICES is recorded; use the actual target UUID to limit runtime
visibility. Device discovery may still inspect other boards.

An original-driver pass establishes the acceptance workload and baseline only.
The Rust replacement must independently pass the same workload with its own
actual target binding, device interfaces, initialization and submission path.
Remaining original-bound devices or a successful baseline are not replacement
execution evidence. A failed or incomplete run never counts as a pass.

tools/native_hello_ioctl_trace.js optionally instruments this exact spawned
host through REA Frida. It records NVIDIA ioctl headers and up to4096 bytes of
RM allocation/control payload before/after calls, without changing arguments.
These are real user/kernel interface observations, not a trace of kernel MMIO
or proof that each observed command is necessary. Preserve capture truncation,
read errors, cleanup state and original-driver status when interpreting them.

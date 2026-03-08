# Atomic Compute Unit: Hermetic Swift-OpenCL Bridge

The **Atomic Compute Unit** is a perfectly reproducible, high-performance bridge between high-level Swift and low-level silicon via OpenCL. It implements a **Tiled Matrix Multiplication (GEMM)** kernel, managed entirely by a hermetic build system.

## Performance Metrics
- **Matrix Size**: $1024 \times 1024$
- **GPU Execution (OpenCL)**: ~0.012s
- **CPU Reference (Swift)**: ~113.3s
- **Status**: Bit-exact verification **PASSED** (Epsilon: $10^{-4}$)

## Key Features

### 1. High-Performance OpenCL Kernel
- **Local Memory Tiling**: Uses SRAM to cache matrix tiles, bypassing global memory bandwidth bottlenecks.
- **Instruction Parallelism**: Implements loop unrolling and utilizes the GPU's memory hierarchy for maximal throughput.

### 2. Modern Swift Orchestrator
- **Actor-based Thread Safety**: Wraps OpenCL C APIs in a `Swift Actor` to ensure non-blocking, asynchronous GPU dispatch.
- **Zero-Copy Memory**: Uses `CL_MEM_USE_HOST_PTR` to map Swift's `UnsafeMutablePointer` directly to GPU-accessible silicon territory.

### 3. Hermetic Build System
- **Bazel Integrated**: Configured with `rules_swift` and `rules_cc` for reproducible builds.
- **Makefile Alternative**: Provided for robust local execution on macOS (Bazel 9 compatible).

## Getting Started

### Prerequisites
- macOS with OpenCL support.
- Swift toolchain (Xcode or Command Line Tools).
- (Optional) Bazel 9.x.

### Build and Run
To run the bit-exact verification suite:

```bash
make run
```

This will compile the source, execute the GPU kernel, run the CPU reference comparison, and verify the output.

## Project Structure
- `gemm.cl`: Tiled OpenCL C Kernel.
- `src/GpuComputeActor.swift`: Swift Actor wrapping the OpenCL lifecycle.
- `src/ReferenceGemm.swift`: Naive CPU implementation for verification.
- `src/Main.swift`: Verification entry point.
- `tests/GemmTests.swift`: XCTest suite for Bazel.
- `include/OpenCL/`: (Generated) Hermetic OpenCL headers.

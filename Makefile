# Atomic Compute Unit: Swift-OpenCL Makefile
# Provides a high-performance, reproducible build for the GEMM bridge.

SWIFTC = swiftc
FLAGS = -Xfrontend -enable-experimental-concurrency -I include
LIBS = -framework OpenCL
SRC = src/GpuComputeActor.swift src/ReferenceGemm.swift
MAIN = src/Main.swift
OUT = atomic_gemm

.PHONY: all build run clean verify

all: build

build:
	$(SWIFTC) $(FLAGS) $(SRC) $(MAIN) $(LIBS) -o $(OUT)

run: build
	./$(OUT)

verify: build
	./$(OUT)

clean:
	rm -f $(OUT) gemm_verify gemm_test

# High-Performance Matrix Multiplication (OpenMP & CUDA) — Build System

CC         ?= gcc
NVCC       ?= nvcc
N          ?= 2048
BLOCK_SIZE ?= 8
TILE_WIDTH ?= 16
CUDA_ARCH  ?= sm_75

CFLAGS     := -O3 -Wall -Wextra -DN=$(N)
OMP_FLAGS  ?= -fopenmp
NVCCFLAGS  := -O3 -arch=$(CUDA_ARCH) -DN=$(N)

BIN_DIR    := bin

.PHONY: all cpu seq openmp cuda test plots clean

all: cpu

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

cpu: seq openmp

seq: $(BIN_DIR)
	$(CC) $(CFLAGS) src/cpu/matrixmult_seq.c -o $(BIN_DIR)/matrixmult_seq -lm

openmp: $(BIN_DIR)
	$(CC) $(CFLAGS) $(OMP_FLAGS) src/cpu/matrixmult_openmp.c -o $(BIN_DIR)/matrixmult_openmp -lm || \
	(echo "Note: OpenMP runtime not found on '$(CC)'; compiling portable single-thread fallback..." && \
	 $(CC) $(CFLAGS) -Wno-unknown-pragmas src/cpu/matrixmult_openmp.c -o $(BIN_DIR)/matrixmult_openmp -lm)

cuda: $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) -DBLOCK_SIZE=$(BLOCK_SIZE) src/cuda/matrixmult_cuda_naive.cu -o $(BIN_DIR)/matrixmult_cuda_naive
	$(NVCC) $(NVCCFLAGS) -DTILE_WIDTH=$(TILE_WIDTH) src/cuda/matrixmult_cuda_tiled.cu -o $(BIN_DIR)/matrixmult_cuda_tiled

test:
	$(MAKE) cpu N=512
	./$(BIN_DIR)/matrixmult_seq
	./$(BIN_DIR)/matrixmult_openmp
	rm -f mat-res.txt

plots:
	python3 scripts/plot_benchmarks.py

clean:
	rm -rf $(BIN_DIR) mat-res.txt mat-res-cuda.txt

# NemoChonk-Nano-95B-A7B-Preview Custom CUDA 13 Engine
# Targets both NVIDIA RTX PRO 6000 Blackwell (sm_120a) and DGX Spark GB10 (sm_121a).
#
# Usage:
#   make -j8                    # Build fatbin for BOTH sm_120a and sm_121a
#   make -j8 TARGET=spark       # Build for DGX Spark (sm_121a) only
#   make -j8 TARGET=pro6000     # Build for RTX PRO 6000 (sm_120a) only
#   make test                   # Build and run GPU numerical parity + microbench suite

NVCC      ?= nvcc
CXX       ?= g++
CC        ?= gcc
BUILD_DIR ?= build
TARGET    ?= both

ifeq ($(TARGET),spark)
  GENCODE := -gencode arch=compute_121a,code=sm_121a
else ifeq ($(TARGET),pro6000)
  GENCODE := -gencode arch=compute_120a,code=sm_120a
else
  GENCODE := -gencode arch=compute_120a,code=sm_120a -gencode arch=compute_121a,code=sm_121a
endif

CUDA_INC  := /usr/local/cuda/include
COMMON_INC := -Iinclude -I$(CUDA_INC)
DEPFLAGS  := -MMD -MP

CXXFLAGS  := -O3 -std=c++17 -Wall -Wextra -Wno-unused-parameter -pthread $(COMMON_INC) $(DEPFLAGS)
CFLAGS    := -O3 -std=c11 -Wall -Wextra -Wno-unused-parameter -pthread -fPIC $(COMMON_INC) $(DEPFLAGS)
NVCCFLAGS := -O3 -std=c++17 $(GENCODE) --use_fast_math -Xptxas=-v $(COMMON_INC) $(DEPFLAGS) \
             -Xcompiler "-Wall -Wno-unused-parameter -pthread"
LDFLAGS   := -lcublasLt -lcublas -lcuda -lpthread -ldl -lrt

KERNEL_SRCS := \
	src/kernels/wide_residual.cu \
	src/kernels/quant_gemm.cu \
	src/kernels/gdp_kernels.cu \
	src/kernels/sparse_mqa_kernels.cu \
	src/kernels/moe_kernels.cu \
	src/kernels/lm_head_mtp.cu \
	src/kernels/vision_kernels.cu

KERNEL_OBJS := $(patsubst src/kernels/%.cu,$(BUILD_DIR)/k_%.o,$(KERNEL_SRCS))
LOADER_OBJ  := $(BUILD_DIR)/weight_loader.o
SHM_OBJ     := $(BUILD_DIR)/shm_ring.o
SHM_SO      := $(BUILD_DIR)/libnc_shm.so
ENGINE_OBJ  := $(BUILD_DIR)/engine.o
MAIN_OBJ    := $(BUILD_DIR)/main.o
TEST_OBJ    := $(BUILD_DIR)/test_kernels.o

ALL_BINS := $(BUILD_DIR)/nemochonk_engine $(BUILD_DIR)/test_kernels $(SHM_SO)

all: $(ALL_BINS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/k_%.o: src/kernels/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -MF $(@:.o=.d) -c $< -o $@

$(LOADER_OBJ): src/weight_loader.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -MF $(@:.o=.d) -c $< -o $@

$(SHM_OBJ): src/shm_ring.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -MF $(@:.o=.d) -c $< -o $@

$(SHM_SO): $(SHM_OBJ) | $(BUILD_DIR)
	$(CC) -shared -o $@ $< -lpthread -lrt

$(ENGINE_OBJ): src/engine.cu | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -MF $(@:.o=.d) -c $< -o $@

$(MAIN_OBJ): src/main.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -MF $(@:.o=.d) -c $< -o $@

$(TEST_OBJ): tests/test_kernels.cu | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -MF $(@:.o=.d) -c $< -o $@

$(BUILD_DIR)/nemochonk_engine: $(KERNEL_OBJS) $(LOADER_OBJ) $(SHM_OBJ) $(ENGINE_OBJ) $(MAIN_OBJ)
	$(NVCC) $(GENCODE) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_kernels: $(KERNEL_OBJS) $(LOADER_OBJ) $(SHM_OBJ) $(ENGINE_OBJ) $(TEST_OBJ)
	$(NVCC) $(GENCODE) $^ -o $@ $(LDFLAGS)

test: $(BUILD_DIR)/test_kernels
	./$(BUILD_DIR)/test_kernels

clean:
	rm -rf $(BUILD_DIR)

-include $(wildcard $(BUILD_DIR)/*.d)

.PHONY: all test clean

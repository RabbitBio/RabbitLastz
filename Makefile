# Portable high-performance Makefile for Lastz / RabbitLastz (x86-64 AVX-512/AVX2 & ARMv9 SVE2+SME)
# Auto-selects compiler and ISA:
#   x86-64: make [ISA=native|avx512|avx512bw|avx2|scalar]
#   ARMv9 : make CC=clang ISA=armv9 [USE_OPENMP=1] [LASTZ_BIN=lastz] lastz
#           make CC=clang ISA=armv9-nosme|armv8|scalar|native
# Zero external library dependencies beyond -lm -lpthread (vendors libdeflate v1.22)

ARCH ?= $(shell uname -m)

ifeq ($(origin CC),default)
  ifneq ($(wildcard /opt/intel/oneapi/compiler/latest/bin/icx),)
    CC := /opt/intel/oneapi/compiler/latest/bin/icx
  else ifneq ($(wildcard /opt/intel/oneapi/compiler/2024.0/bin/icx),)
    CC := /opt/intel/oneapi/compiler/2024.0/bin/icx
  else ifneq ($(shell command -v icx 2>/dev/null),)
    CC := icx
  else ifneq ($(shell command -v clang 2>/dev/null),)
    CC := clang
  else
    CC := gcc
  endif
endif

ISA        ?= native
USE_OPENMP ?= 0
LASTZ_BIN  ?= rabbitlastz

VERSION_DEFS := \
	-DVERSION_MAJOR="\"1\"" \
	-DVERSION_MINOR="\"04\"" \
	-DVERSION_SUBMINOR="\"60\"" \
	-DREVISION_DATE="\"20260928\"" \
	-DSUBVERSION_REV="\"\""

BASE_DEFS := -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE -Dscore_type=I $(VERSION_DEFS) -I. -Ilz_glue -Ihpc_ai -Ithird_party/libdeflate
WARN_BASE := -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -Wno-sign-compare -Wno-unused-but-set-variable

OMP_CFLAGS  :=
OMP_LDFLAGS :=
ifeq ($(USE_OPENMP),1)
  OMP_CFLAGS  := -fopenmp -DFAST_LASTZ_USE_OPENMP
  OMP_LDFLAGS := -fopenmp
endif

ifeq ($(ARCH),aarch64)
  ARMV9_SME_FLAGS   := -march=armv9-a+sve2+sve2-bitperm+i8mm+bf16+sme+sme-i16i64+sme-f64f64
  ARMV9_NOSME_FLAGS := -march=armv9-a+sve2+sve2-bitperm+i8mm+bf16
  ARMV8_FLAGS       := -march=armv8.2-a+dotprod

  ifeq ($(ISA),armv9)
    ARM_ARCH_FLAGS := $(ARMV9_SME_FLAGS)
  else ifeq ($(ISA),armv9-nosme)
    ARM_ARCH_FLAGS := $(ARMV9_NOSME_FLAGS)
  else ifeq ($(ISA),armv8)
    ARM_ARCH_FLAGS := $(ARMV8_FLAGS)
  else ifeq ($(ISA),scalar)
    ARM_ARCH_FLAGS := -march=armv8-a
  else
    ARM_ARCH_FLAGS := -mcpu=native
  endif

  ifneq ($(findstring clang,$(CC)),)
    CLANG_RT_BUILTINS := $(wildcard $(shell $(CC) --print-libgcc-file-name --rtlib=compiler-rt 2>/dev/null))
    OPT_CFLAGS  := -O3 $(ARM_ARCH_FLAGS) $(WARN_BASE) -Wno-deprecated-non-prototype
    OPT_LDFLAGS := -O3 $(ARM_ARCH_FLAGS) $(CLANG_RT_BUILTINS)
  else
    OPT_CFLAGS  := -O3 $(ARM_ARCH_FLAGS) $(WARN_BASE)
    OPT_LDFLAGS := -O3 $(ARM_ARCH_FLAGS)
  endif
  LDEF_CPU_SRC := third_party/libdeflate/lib/arm/cpu_features.c
else
  AVX512_PORTABLE_FLAGS   := -march=x86-64-v3 -mavx512f -mavx512cd -mavx512bw -mavx512dq -mavx512vl -mavx512vbmi -mavx512vbmi2 -mavx512bitalg -mavx512vnni
  AVX512BW_PORTABLE_FLAGS := -march=x86-64-v3 -mavx512f -mavx512cd -mavx512bw -mavx512dq -mavx512vl

  ifeq ($(ISA),avx512)
    ifneq ($(findstring icx,$(CC)),)
      OPT_CFLAGS  := -O3 $(AVX512_PORTABLE_FLAGS) -fp-model=precise -flto -qopt-zmm-usage=high $(WARN_BASE) -Wno-deprecated-non-prototype
      OPT_LDFLAGS := -O3 $(AVX512_PORTABLE_FLAGS) -fp-model=precise -flto
    else ifneq ($(findstring clang,$(CC)),)
      OPT_CFLAGS  := -O3 $(AVX512_PORTABLE_FLAGS) -flto $(WARN_BASE) -Wno-deprecated-non-prototype
      OPT_LDFLAGS := -O3 $(AVX512_PORTABLE_FLAGS) -flto
    else
      OPT_CFLAGS  := -O3 $(AVX512_PORTABLE_FLAGS) -mprefer-vector-width=512 -flto=auto $(WARN_BASE)
      OPT_LDFLAGS := -O3 $(AVX512_PORTABLE_FLAGS) -mprefer-vector-width=512 -flto=auto
    endif
  else ifeq ($(ISA),avx512bw)
    ifneq ($(findstring icx,$(CC)),)
      OPT_CFLAGS  := -O3 $(AVX512BW_PORTABLE_FLAGS) -fp-model=precise -flto -qopt-zmm-usage=high $(WARN_BASE) -Wno-deprecated-non-prototype
      OPT_LDFLAGS := -O3 $(AVX512BW_PORTABLE_FLAGS) -fp-model=precise -flto
    else ifneq ($(findstring clang,$(CC)),)
      OPT_CFLAGS  := -O3 $(AVX512BW_PORTABLE_FLAGS) -flto $(WARN_BASE) -Wno-deprecated-non-prototype
      OPT_LDFLAGS := -O3 $(AVX512BW_PORTABLE_FLAGS) -flto
    else
      OPT_CFLAGS  := -O3 $(AVX512BW_PORTABLE_FLAGS) -mprefer-vector-width=512 -flto=auto $(WARN_BASE)
      OPT_LDFLAGS := -O3 $(AVX512BW_PORTABLE_FLAGS) -mprefer-vector-width=512 -flto=auto
    endif
  else ifeq ($(ISA),avx2)
    ifneq ($(findstring icx,$(CC)),)
      OPT_CFLAGS  := -O3 -mavx2 -mbmi2 -mlzcnt -mpopcnt -mfma -mno-avx512f -fp-model=precise -flto $(WARN_BASE) -Wno-deprecated-non-prototype
      OPT_LDFLAGS := -O3 -fp-model=precise -flto
    else ifneq ($(findstring clang,$(CC)),)
      OPT_CFLAGS  := -O3 -mavx2 -mbmi2 -mlzcnt -mpopcnt -mfma -mno-avx512f -flto $(WARN_BASE) -Wno-deprecated-non-prototype
      OPT_LDFLAGS := -O3 -mavx2 -mbmi2 -mlzcnt -mpopcnt -mfma -mno-avx512f -flto
    else
      OPT_CFLAGS  := -O3 -mavx2 -mbmi2 -mlzcnt -mpopcnt -mfma -mno-avx512f -flto=auto $(WARN_BASE)
      OPT_LDFLAGS := -O3 -mavx2 -mbmi2 -mlzcnt -mpopcnt -mfma -mno-avx512f -flto=auto
    endif
  else ifeq ($(ISA),scalar)
    ifneq ($(findstring icx,$(CC)),)
      OPT_CFLAGS  := -O3 -mno-avx2 -mno-sse4.1 -fp-model=precise -flto $(WARN_BASE) -Wno-deprecated-non-prototype
      OPT_LDFLAGS := -O3 -fp-model=precise -flto
    else ifneq ($(findstring clang,$(CC)),)
      OPT_CFLAGS  := -O3 -mno-avx2 -mno-sse4.1 -flto $(WARN_BASE) -Wno-deprecated-non-prototype
      OPT_LDFLAGS := -O3 -mno-avx2 -mno-sse4.1 -flto
    else
      OPT_CFLAGS  := -O3 -mno-avx2 -mno-sse4.1 -flto=auto $(WARN_BASE)
      OPT_LDFLAGS := -O3 -mno-avx2 -mno-sse4.1 -flto=auto
    endif
  else
    ifneq ($(findstring icx,$(CC)),)
      OPT_CFLAGS  := -O3 -xHost -fp-model=precise -flto -qopt-zmm-usage=high $(WARN_BASE) -Wno-deprecated-non-prototype
      OPT_LDFLAGS := -O3 -fp-model=precise -flto
    else ifneq ($(findstring clang,$(CC)),)
      OPT_CFLAGS  := -O3 -march=native -mtune=native -flto $(WARN_BASE) -Wno-deprecated-non-prototype
      OPT_LDFLAGS := -O3 -march=native -flto
    else
      OPT_CFLAGS  := -O3 -march=native -mtune=native -mprefer-vector-width=512 -flto=auto $(WARN_BASE)
      OPT_LDFLAGS := -O3 -march=native -mprefer-vector-width=512 -flto=auto
    endif
  endif
  LDEF_CPU_SRC := third_party/libdeflate/lib/x86/cpu_features.c
endif

EXTRA_CFLAGS  ?=
EXTRA_LDFLAGS ?=
CFLAGS  ?= $(OPT_CFLAGS) $(OMP_CFLAGS) $(BASE_DEFS) $(EXTRA_CFLAGS)
LDFLAGS ?= $(OPT_LDFLAGS) $(OMP_LDFLAGS) $(EXTRA_LDFLAGS) -lm -lpthread

GLUE_CORE_SRCS = \
	lz_glue/gapped_extend.c \
	lz_glue/segment.c \
	lz_glue/edit_script.c \
	lz_glue/dna_utilities.c \
	lz_glue/sequences.c \
	lz_glue/cigar.c \
	lz_glue/genpaf.c \
	lz_glue/seeds.c \
	lz_glue/utilities.c \
	lz_glue/align_diffs.c \
	lz_glue/identity_dist.c \
	lz_glue/coverage_dist.c \
	lz_glue/continuity_dist.c

GLUE_CLI_SRCS = \
	lz_glue/lastz.c \
	lz_glue/infer_scores.c \
	lz_glue/pos_table.c \
	lz_glue/quantum.c \
	lz_glue/seed_search.c \
	lz_glue/diag_hash.c \
	lz_glue/chain.c \
	lz_glue/tweener.c \
	lz_glue/masking.c \
	lz_glue/output.c \
	lz_glue/gfa.c \
	lz_glue/lav.c \
	lz_glue/axt.c \
	lz_glue/maf.c \
	lz_glue/sam.c \
	lz_glue/text_align.c \
	lz_glue/capsule.c

LDEF_SRCS = \
	third_party/libdeflate/lib/deflate_decompress.c \
	third_party/libdeflate/lib/gzip_decompress.c \
	third_party/libdeflate/lib/zlib_decompress.c \
	third_party/libdeflate/lib/crc32.c \
	third_party/libdeflate/lib/adler32.c \
	third_party/libdeflate/lib/utils.c \
	$(LDEF_CPU_SRC)

HPC_AI_SRCS = \
	hpc_ai/twilight_featurizer.c \
	hpc_ai/twilight_engine_a.c \
	hpc_ai/twilight_featurizer_b.c \
	hpc_ai/twilight_engine_b.c \
	hpc_ai/twilight_lastz_bridge.c

GLUE_CORE_OBJS = $(GLUE_CORE_SRCS:.c=.o)
GLUE_CLI_OBJS  = $(GLUE_CLI_SRCS:.c=.o)
HPC_AI_OBJS    = $(HPC_AI_SRCS:.c=.o)
CORE_OBJS      = fast_engine.o $(GLUE_CORE_OBJS)
LDEF_OBJS      = $(LDEF_SRCS:.c=.o)

PREFIX ?= /usr/local
BINDIR ?= $(PREFIX)/bin

all: rabbitlastz rabbitlastz-fill dropin bench_1core

fast_cli_bridge.o: fast_cli_bridge.c fast_cli_bridge.h arm_sve2_engine.h
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

bench_1core: bench_1core.o $(CORE_OBJS)
	$(CC) $^ -o $@ $(LDFLAGS)

rabbitlastz-fill: alnfill_fast.o fast_red.o $(CORE_OBJS) $(LDEF_OBJS)
	$(CC) $^ -o $@ $(LDFLAGS)

$(LASTZ_BIN): fast_cli_bridge.o fast_red.o $(HPC_AI_OBJS) $(GLUE_CLI_OBJS) $(GLUE_CORE_OBJS) $(LDEF_OBJS)
	$(CC) $^ -o $@ $(LDFLAGS)

ifneq ($(LASTZ_BIN),rabbitlastz)
rabbitlastz: $(LASTZ_BIN)
	ln -sf $(LASTZ_BIN) rabbitlastz
endif

dropin: rabbitlastz rabbitlastz-fill
	mkdir -p dropin
	ln -sfn ../rabbitlastz dropin/lastz
	ln -sfn ../rabbitlastz-fill dropin/alnfill

install: rabbitlastz rabbitlastz-fill
	install -d "$(DESTDIR)$(BINDIR)"
	install -m 0755 rabbitlastz rabbitlastz-fill "$(DESTDIR)$(BINDIR)/"

test: rabbitlastz rabbitlastz-fill dropin
	python3 tests/run_regression.py

static-release:
	bash scripts/build_static_release.sh

clean:
	rm -f *.o hpc_ai/*.o lz_glue/*.o third_party/libdeflate/lib/*.o third_party/libdeflate/lib/x86/*.o third_party/libdeflate/lib/arm/*.o \
	      bench_1core rabbitlastz lastz rabbitlastz-fill alnfill_fast fast_lastz \
	      *.profraw *.profdata *.gcda *.gcno
	rm -rf dropin

.PHONY: all dropin install test static-release clean

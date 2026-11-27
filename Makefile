# Portable high-performance Makefile for fast_lastz / alnfill_fast
# Auto-selects Intel icx -> clang -> gcc with native AVX-512BW/VBMI + BMI2 + LTO
# Zero external library dependencies beyond -lm -lpthread (vendors libdeflate v1.22)

ifeq ($(origin CC),default)
  ifneq ($(wildcard /opt/intel/oneapi/compiler/2024.0/bin/icx),)
    CC := /opt/intel/oneapi/compiler/2024.0/bin/icx
  else ifneq ($(shell command -v icx 2>/dev/null),)
    CC := icx
  else ifneq ($(shell command -v clang 2>/dev/null),)
    CC := clang
  else
    CC := gcc
  endif
endif

BASE_DEFS := -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE -Dscore_type=I -Ilz_glue -Ithird_party/libdeflate
WARN_BASE := -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -Wno-sign-compare

ifneq ($(findstring icx,$(CC)),)
  OPT_CFLAGS  := -O3 -xHost -flto -qopt-zmm-usage=high $(WARN_BASE) -Wno-deprecated-non-prototype
  OPT_LDFLAGS := -O3 -flto
else ifneq ($(findstring clang,$(CC)),)
  OPT_CFLAGS  := -O3 -march=native -mtune=native -flto $(WARN_BASE) -Wno-deprecated-non-prototype
  OPT_LDFLAGS := -O3 -march=native -flto
else
  OPT_CFLAGS  := -O3 -march=native -mtune=native -flto=auto $(WARN_BASE)
  OPT_LDFLAGS := -O3 -march=native -flto=auto
endif

CFLAGS  ?= $(OPT_CFLAGS) $(BASE_DEFS)
LDFLAGS ?= $(OPT_LDFLAGS) -lm -lpthread

GLUE_SRCS = \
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

LDEF_SRCS = \
	third_party/libdeflate/lib/deflate_decompress.c \
	third_party/libdeflate/lib/gzip_decompress.c \
	third_party/libdeflate/lib/zlib_decompress.c \
	third_party/libdeflate/lib/crc32.c \
	third_party/libdeflate/lib/adler32.c \
	third_party/libdeflate/lib/utils.c \
	third_party/libdeflate/lib/x86/cpu_features.c

CORE_OBJS = fast_engine.o $(GLUE_SRCS:.c=.o)
LDEF_OBJS = $(LDEF_SRCS:.c=.o)

all: bench_1core alnfill_fast fast_lastz

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

bench_1core: bench_1core.o $(CORE_OBJS)
	$(CC) $^ -o $@ $(LDFLAGS)

alnfill_fast: alnfill_fast.o $(CORE_OBJS) $(LDEF_OBJS)
	$(CC) $^ -o $@ $(LDFLAGS)

fast_lastz: fast_lastz_cli.o $(CORE_OBJS) $(LDEF_OBJS)
	$(CC) $^ -o $@ $(LDFLAGS)

clean:
	rm -f *.o lz_glue/*.o third_party/libdeflate/lib/*.o third_party/libdeflate/lib/x86/*.o \
	      bench_1core alnfill_fast fast_lastz *.profraw *.profdata *.gcda *.gcno

.PHONY: all clean

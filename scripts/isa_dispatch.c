/*
 * isa_dispatch.c — Zero-overhead static x86-64 CPUID + XGETBV launcher for
 * standalone RabbitLastz binary distributions (rabbitlastz / rabbitlastz-fill).
 *
 * Resolves /proc/self/exe (working transparently across PATH lookups and
 * dropin/lastz or dropin/alnfill symlinks), detects the highest instruction-set
 * tier supported by BOTH hardware CPUID and the OS kernel XSAVE state
 * (avx512 -> avx512bw -> avx2 -> scalar, overridable via RABBITLASTZ_ISA), and replaces the
 * current process image in-place via execv().
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <limits.h>
#include <errno.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>

static inline uint64_t xgetbv_xcr0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}

static const char *detect_best_isa(void) {
    const char *env_isa = getenv("RABBITLASTZ_ISA");
    if (env_isa && *env_isa) {
        if (strcmp(env_isa, "avx512")   == 0 ||
            strcmp(env_isa, "avx512bw") == 0 ||
            strcmp(env_isa, "avx2")     == 0 ||
            strcmp(env_isa, "scalar")   == 0) {
            return env_isa;
        }
    }

    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return "scalar";

    // Require SSSE3(9), FMA(12), SSE4.1(19), SSE4.2(20), POPCNT(23), OSXSAVE(27), AVX(28)
    const unsigned int need_l1_ecx =
        (1u << 9) | (1u << 12) | (1u << 19) | (1u << 20) |
        (1u << 23) | (1u << 27) | (1u << 28);
    if ((ecx & need_l1_ecx) != need_l1_ecx) return "scalar";

    // Check LZCNT / ABM (extended leaf 0x80000001 ECX bit 5)
    unsigned int ext_max = __get_cpuid_max(0x80000000u, NULL);
    if (ext_max < 0x80000001u) return "scalar";
    unsigned int e_eax = 0, e_ebx = 0, e_ecx = 0, e_edx = 0;
    __cpuid(0x80000001u, e_eax, e_ebx, e_ecx, e_edx);
    if (!(e_ecx & (1u << 5))) return "scalar";

    // Check OS XCR0 saves XMM (bit 1) and YMM (bit 2)
    uint64_t xcr0 = xgetbv_xcr0();
    if ((xcr0 & 0x6ULL) != 0x6ULL) return "scalar";

    // Check leaf 7 subleaf 0 for BMI1(3), AVX2(5), BMI2(8)
    unsigned int max_basic = __get_cpuid_max(0, NULL);
    if (max_basic < 7) return "scalar";
    unsigned int l7_eax = 0, l7_ebx = 0, l7_ecx = 0, l7_edx = 0;
    __cpuid_count(7, 0, l7_eax, l7_ebx, l7_ecx, l7_edx);

    const unsigned int need_avx2_ebx = (1u << 3) | (1u << 5) | (1u << 8);
    if ((l7_ebx & need_avx2_ebx) != need_avx2_ebx) return "scalar";

    // Check OS XCR0 saves AVX-512 opmask k0-k7 (bit 5), ZMM_Hi256 (bit 6), Hi16_ZMM (bit 7)
    if ((xcr0 & 0xE6ULL) == 0xE6ULL) {
        // Require AVX512F(16), AVX512DQ(17), AVX512CD(28), AVX512BW(30), AVX512VL(31) in EBX
        const unsigned int need_512_ebx =
            (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
        // Require AVX512VBMI(1), AVX512VBMI2(6), AVX512VNNI(11), AVX512BITALG(12) in ECX
        const unsigned int need_512_ecx =
            (1u << 1) | (1u << 6) | (1u << 11) | (1u << 12);

        if ((l7_ebx & need_512_ebx) == need_512_ebx) {
            if ((l7_ecx & need_512_ecx) == need_512_ecx) {
                return "avx512";
            }
            return "avx512bw";
        }
    }

    return "avx2";
}
#else
static const char *detect_best_isa(void) {
    return "scalar";
}
#endif

#ifndef TARGET_PROG_NAME
#define TARGET_PROG_NAME "rabbitlastz"
#endif

int main(int argc, char **argv) {
    (void)argc;
    char self_path[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", self_path, sizeof(self_path) - 1);
    if (n <= 0) {
        fprintf(stderr, "[E::%s] cannot resolve /proc/self/exe: %s\n",
                TARGET_PROG_NAME, strerror(errno));
        return 127;
    }
    self_path[n] = '\0';

    char *slash = strrchr(self_path, '/');
    if (!slash) {
        fprintf(stderr, "[E::%s] unexpected executable path: %s\n",
                TARGET_PROG_NAME, self_path);
        return 127;
    }
    *slash = '\0';

    const char *isa = detect_best_isa();
    char target_bin[PATH_MAX + 128];
    snprintf(target_bin, sizeof(target_bin), "%s/libexec/%s-%s",
             self_path, TARGET_PROG_NAME, isa);

    execv(target_bin, argv);

    // Fallback chain: avx512 -> avx512bw -> avx2 -> scalar if a partial bundle was unpacked
    if (strcmp(isa, "avx512") == 0) {
        snprintf(target_bin, sizeof(target_bin), "%s/libexec/%s-avx512bw",
                 self_path, TARGET_PROG_NAME);
        execv(target_bin, argv);
    }
    if (strcmp(isa, "avx512") == 0 || strcmp(isa, "avx512bw") == 0) {
        snprintf(target_bin, sizeof(target_bin), "%s/libexec/%s-avx2",
                 self_path, TARGET_PROG_NAME);
        execv(target_bin, argv);
    }
    if (strcmp(isa, "scalar") != 0) {
        snprintf(target_bin, sizeof(target_bin), "%s/libexec/%s-scalar",
                 self_path, TARGET_PROG_NAME);
        execv(target_bin, argv);
    }

    fprintf(stderr, "[E::%s] failed to exec %s: %s\n",
            TARGET_PROG_NAME, target_bin, strerror(errno));
    return 127;
}

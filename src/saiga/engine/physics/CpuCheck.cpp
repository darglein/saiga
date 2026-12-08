/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// The CPU check of the physics code (S28 P2). Part of the main engine sources (not the physics object library):
// compiled without AVX, so the check itself cannot fault on an old CPU. It runs as a load-time initializer of higher
// priority than Jolt's static initializers (12 objects of libJolt.a have initializers with VEX code): constructor(101)
// on GCC / Clang, init_seg(lib) on MSVC.

#include "saiga/engine/physics/CpuCheck.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#    include <immintrin.h>
#    include <intrin.h>
#    define SAIGA_CPU_CHECK_MSVC 1
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#    include <cpuid.h>
#    define SAIGA_CPU_CHECK_GNU 1
#endif

namespace Saiga
{
namespace Engine
{
namespace
{
#if defined(SAIGA_CPU_CHECK_MSVC) || defined(SAIGA_CPU_CHECK_GNU)
struct CpuIdRegs
{
    unsigned a = 0, b = 0, c = 0, d = 0;
};

CpuIdRegs cpuid(unsigned leaf, unsigned sub)
{
    CpuIdRegs r;
#    ifdef SAIGA_CPU_CHECK_MSVC
    int regs[4] = {0, 0, 0, 0};
    __cpuidex(regs, int(leaf), int(sub));
    r.a = unsigned(regs[0]);
    r.b = unsigned(regs[1]);
    r.c = unsigned(regs[2]);
    r.d = unsigned(regs[3]);
#    else
    __cpuid_count(leaf, sub, r.a, r.b, r.c, r.d);
#    endif
    return r;
}

unsigned long long xgetbv0()
{
#    ifdef SAIGA_CPU_CHECK_MSVC
    return _xgetbv(0);
#    else
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (static_cast<unsigned long long>(hi) << 32) | lo;
#    endif
}

bool computeSupported()
{
    const unsigned maxLeaf = cpuid(0, 0).a;
    if (maxLeaf < 7) return false;
    const CpuIdRegs l1 = cpuid(1, 0);
    const bool fma     = (l1.c >> 12) & 1;
    const bool osxsave = (l1.c >> 27) & 1;
    const bool avx     = (l1.c >> 28) & 1;
    const bool f16c    = (l1.c >> 29) & 1;
    if (!(fma && osxsave && avx && f16c)) return false;
    // The OS saves the XMM and YMM state
    if ((xgetbv0() & 6) != 6) return false;
    const CpuIdRegs l7 = cpuid(7, 0);
    const bool bmi1    = (l7.b >> 3) & 1;
    const bool avx2    = (l7.b >> 5) & 1;
    if (!(bmi1 && avx2)) return false;
    const unsigned maxExt = cpuid(0x80000000u, 0).a;
    if (maxExt < 0x80000001u) return false;
    const bool lzcnt = (cpuid(0x80000001u, 0).c >> 5) & 1;
    return lzcnt;
}
#else
bool computeSupported()
{
    return true;
}
#endif

std::atomic<int> checked{0};  // 0: not yet, 1: supported

void runCheck()
{
    if (checked.load(std::memory_order_acquire) == 1) return;
    if (!computeSupported())
    {
        std::fprintf(stderr, "saiga_engine needs an x86-64-v3 CPU (AVX2)\n");
        std::fflush(stderr);
        std::abort();
    }
    checked.store(1, std::memory_order_release);
}

#if defined(_MSC_VER)
// The initializers of this translation unit run in the library segment, before the user segment of Jolt's objects
#    pragma warning(disable : 4073)  // "initializers put in library initialization area": intended
#    pragma init_seg(lib)
struct CpuCheckAtLoad
{
    CpuCheckAtLoad() { runCheck(); }
};
CpuCheckAtLoad cpuCheckAtLoad;
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((constructor(101))) void cpuCheckAtLoad()
{
    runCheck();
}
#endif
}  // namespace

bool physicsCpuSupported()
{
    static const bool supported = computeSupported();
    return supported;
}

void checkPhysicsCpu()
{
    runCheck();
}

}  // namespace Engine
}  // namespace Saiga

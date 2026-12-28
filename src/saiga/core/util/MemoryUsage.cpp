/*
 * Author:  David Robert Nadeau
 * Site:    http://NadeauSoftware.com/
 * License: Creative Commons Attribution 3.0 Unported License
 *          http://creativecommons.org/licenses/by/3.0/deed.en_US
 */

#if defined(_WIN32)
#    include <windows.h>
//
#    include <psapi.h>



#elif defined(__unix__) || defined(__unix) || defined(unix) || (defined(__APPLE__) && defined(__MACH__))
#    if defined(__linux__) || defined(__linux) || defined(linux) || defined(__gnu_linux__)
#        include "sys/sysinfo.h"
#    endif
#    include "sys/types.h"

#    include <sys/resource.h>
#    include <unistd.h>

#    if defined(__APPLE__) && defined(__MACH__)
#        include <mach/mach.h>

#    elif (defined(_AIX) || defined(__TOS__AIX__)) || \
        (defined(__sun__) || defined(__sun) || defined(sun) && (defined(__SVR4) || defined(__svr4__)))
#        include <fcntl.h>
#        include <procfs.h>

#    elif defined(__linux__) || defined(__linux) || defined(linux) || defined(__gnu_linux__)
#        include <cinttypes>
#        include <cstdlib>
#        include <fstream>
#        include <stdio.h>

#    endif

#else

#endif


#include "MemoryUsage.h"

#include <algorithm>


static size_t getMaxSystemMemory()
{
#if defined(_WIN32)
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    GlobalMemoryStatusEx(&status);
    return status.ullTotalPhys;
#else
    size_t pages     = sysconf(_SC_PHYS_PAGES);
    size_t page_size = sysconf(_SC_PAGE_SIZE);
    return pages * page_size;
#endif
}


#if defined(__linux__) || defined(__linux) || defined(linux) || defined(__gnu_linux__)
// Returns the value of 'target' in /proc/meminfo in bytes or -1 if it is missing.
inline long long get_val(const std::string& target, const std::string& content)
{
    std::size_t start = content.find(target);
    if (start == std::string::npos) return -1;
    const char* begin = content.c_str() + start + target.length();
    char* end         = nullptr;
    long long value   = std::strtoll(begin, &end, 10);
    if (end == begin || value < 0) return -1;
    // The unit in /proc/meminfo is "kB", which is actually KiB.
    return value * 1024;
}
#endif

static size_t getUsedSystemMemory()
{
#if defined(_WIN32)
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    GlobalMemoryStatusEx(&status);
    return status.ullTotalPhys - status.ullAvailPhys;
#elif defined(__APPLE__) && defined(__MACH__)
    vm_size_t page_size = 0;
    mach_port_t host    = mach_host_self();
    size_t used_bytes   = 0;
    if (host != MACH_PORT_NULL)
    {
        vm_statistics64_data_t vm_stats;
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        if (host_page_size(host, &page_size) == KERN_SUCCESS &&
            host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm_stats), &count) == KERN_SUCCESS)
        {
            size_t used_pages = static_cast<size_t>(vm_stats.active_count) + static_cast<size_t>(vm_stats.wire_count) +
                                static_cast<size_t>(vm_stats.compressor_page_count);
            used_bytes = used_pages * static_cast<size_t>(page_size);
        }
        mach_port_deallocate(mach_task_self(), host);
    }
    return used_bytes;
#elif defined(__linux__) || defined(__linux) || defined(linux) || defined(__gnu_linux__)
    std::ifstream proc_meminfo("/proc/meminfo");
    if (proc_meminfo.good())
    {
        std::string content((std::istreambuf_iterator<char>(proc_meminfo)), std::istreambuf_iterator<char>());
        long long total = get_val("MemTotal:", content);
        long long avail = get_val("MemAvailable:", content);
        // MemAvailable is missing on old kernels, use sysinfo below then
        if (total >= 0 && avail >= 0 && avail <= total) return size_t(total - avail);
    }

    struct sysinfo memInfo;
    sysinfo(&memInfo);

    size_t physMemUsed = memInfo.totalram - memInfo.freeram;
    // Multiply in next statement to avoid int overflow on right hand side...
    physMemUsed *= memInfo.mem_unit;
    return physMemUsed;
#else
    return 0;
#endif
}
/**
 * Returns the peak (maximum so far) resident set size (physical
 * memory use) measured in bytes, or zero if the value cannot be
 * determined on this OS.
 */
static size_t getPeakRSS()
{
#if defined(_WIN32)
    /* Windows -------------------------------------------------- */
    PROCESS_MEMORY_COUNTERS info;
    GetProcessMemoryInfo(GetCurrentProcess(), &info, sizeof(info));
    return (size_t)info.PeakWorkingSetSize;

#elif (defined(_AIX) || defined(__TOS__AIX__)) || \
    (defined(__sun__) || defined(__sun) || defined(sun) && (defined(__SVR4) || defined(__svr4__)))
    /* AIX and Solaris ------------------------------------------ */
    struct psinfo psinfo;
    int fd = -1;
    if ((fd = open("/proc/self/psinfo", O_RDONLY)) == -1) return (size_t)0L; /* Can't open? */
    if (read(fd, &psinfo, sizeof(psinfo)) != sizeof(psinfo))
    {
        close(fd);
        return (size_t)0L; /* Can't read? */
    }
    close(fd);
    return (size_t)(psinfo.pr_rssize * 1024L);

#elif defined(__unix__) || defined(__unix) || defined(unix) || (defined(__APPLE__) && defined(__MACH__))
    /* BSD, Linux, and OSX -------------------------------------- */
    struct rusage rusage;
    getrusage(RUSAGE_SELF, &rusage);
#    if defined(__APPLE__) && defined(__MACH__)
    return (size_t)rusage.ru_maxrss;
#    else
    return (size_t)(rusage.ru_maxrss * 1024L);
#    endif

#else
    /* Unknown OS ----------------------------------------------- */
    return (size_t)0L; /* Unsupported. */
#endif
}



/**
 * Returns the current resident set size (physical memory use) measured
 * in bytes, or zero if the value cannot be determined on this OS.
 */
static size_t getCurrentRSS()
{
#if defined(_WIN32)
    /* Windows -------------------------------------------------- */
    PROCESS_MEMORY_COUNTERS info;
    GetProcessMemoryInfo(GetCurrentProcess(), &info, sizeof(info));
    return (size_t)info.WorkingSetSize;

#elif defined(__APPLE__) && defined(__MACH__)
    /* OSX ------------------------------------------------------ */
    struct mach_task_basic_info info;
    mach_msg_type_number_t infoCount = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &infoCount) != KERN_SUCCESS)
        return (size_t)0L; /* Can't access? */
    return (size_t)info.resident_size;

#elif defined(__linux__) || defined(__linux) || defined(linux) || defined(__gnu_linux__)
    /* Linux ---------------------------------------------------- */
    int64_t rss = 0L;
    FILE* fp    = NULL;
    if ((fp = fopen("/proc/self/statm", "r")) == NULL) return (size_t)0L; /* Can't open? */
    if (fscanf(fp, "%*s%" SCNd64, &rss) != 1)
    {
        fclose(fp);
        return (size_t)0L; /* Can't read? */
    }
    fclose(fp);
    return (size_t)rss * (size_t)sysconf(_SC_PAGESIZE);

#else
    /* AIX, BSD, Solaris, and Unknown OS ------------------------ */
    return (size_t)0L; /* Unsupported. */
#endif
}

namespace Saiga
{
MemoryInfo GetMemoryInfo()
{
    MemoryInfo result;
    result.current_memory_used  = getCurrentRSS();
    // The kernel updates the peak lazily, so it can be smaller than the current value.
    result.max_memory_used      = (std::max)(getPeakRSS(), result.current_memory_used);
    result.max_memory_available = getMaxSystemMemory();
    result.total_memory_used    = getUsedSystemMemory();
    result.valid                = result.current_memory_used > 0 && result.max_memory_used > 0;
    return result;
}

std::ostream& operator<<(std::ostream& strm, const MemoryInfo& mem_info)
{
    strm << "[Memory Info]\n";
    strm << "Current Usage (MB): " << mem_info.current_memory_used / (1000.0 * 1000.0) << "\n";
    strm << "Max Usage (MB):     " << mem_info.max_memory_used / (1000.0 * 1000.0) << "\n";
    strm << "Max Available (MB): " << mem_info.max_memory_available / (1000.0 * 1000.0)<< "\n";
    strm << "Total used (MB): " << mem_info.total_memory_used / (1000.0 * 1000.0);
    return strm;
}

}  // namespace Saiga
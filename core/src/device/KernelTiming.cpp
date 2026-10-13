#include "device/KernelTiming.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cxxabi.h>
#include <map>
#include <vector>

#include "device/Cuda.hpp"

namespace gpufv
{
namespace kernelTiming
{

namespace
{

struct Pending
{
    const char* key;
    cudaEvent_t start;
    cudaEvent_t stop;
};

struct Totals
{
    double ms = 0;
    long calls = 0;
};

std::vector<Pending> pending_;
std::vector<cudaEvent_t> pool_;
std::map<std::string, Totals> totals_;

cudaEvent_t take()
{
    cudaEvent_t e;
    if (pool_.empty())
    {
        GPUFV_CUDA_CHECK(cudaEventCreate(&e));
    }
    else
    {
        e = pool_.back();
        pool_.pop_back();
    }
    return e;
}


void drain()
{
    if (pending_.empty())
    {
        return;
    }
    GPUFV_CUDA_CHECK(cudaEventSynchronize(pending_.back().stop));
    for (const Pending& p : pending_)
    {
        float ms = 0;
        GPUFV_CUDA_CHECK(cudaEventElapsedTime(&ms, p.start, p.stop));
        Totals& t = totals_[p.key];
        t.ms += ms;
        t.calls++;
        pool_.push_back(p.start);
        pool_.push_back(p.stop);
    }
    pending_.clear();
}


//- "function#index" from an extended lambda's type name
//  (__nv_dl_wrapper_t<__nv_dl_tag<signature, &function, index>, ...>)
std::string shortName(const std::string& mangled)
{
    int status = 0;
    char* d = abi::__cxa_demangle(mangled.c_str(), nullptr, nullptr, &status);
    std::string s = (status == 0 && d) ? d : mangled;
    std::free(d);

    std::string name = s;
    const std::size_t tag = s.find("_tag<");
    const std::size_t amp =
        tag == std::string::npos ? tag : s.find(", &", tag);
    if (amp != std::string::npos)
    {
        std::size_t i = amp + 3;
        int depth = 0;
        for (; i < s.size(); i++)
        {
            const char ch = s[i];
            if (ch == '<' || ch == '(')
            {
                depth++;
            }
            else if (ch == '>' || ch == ')')
            {
                if (depth == 0)
                {
                    break;
                }
                depth--;
            }
            else if (ch == ',' && depth == 0)
            {
                break;
            }
        }
        name = s.substr(amp + 3, i - amp - 3);
        std::size_t j = i;
        while (j < s.size() && !std::isdigit(static_cast<unsigned char>(s[j])))
        {
            j++;
        }
        std::size_t k = j;
        while (k < s.size() && std::isdigit(static_cast<unsigned char>(s[k])))
        {
            k++;
        }
        if (k > j)
        {
            name += "#" + s.substr(j, k - j);
        }
    }

    for (const char* strip : {"(anonymous namespace)::", "gpufv::"})
    {
        const std::string p(strip);
        for (std::size_t at; (at = name.find(p)) != std::string::npos;)
        {
            name.erase(at, p.size());
        }
    }
    return name;
}

} // namespace


bool enabled()
{
    static const bool on = []
    {
        const char* e = std::getenv("GPUFV_KERNEL_TIMING");
        return e && *e && std::string(e) != "0";
    }();
    return on;
}


int begin(const char* key, cudaStream_t stream)
{
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    GPUFV_CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    if (status != cudaStreamCaptureStatusNone)
    {
        return -1;
    }
    Pending p;
    p.key = key;
    p.start = take();
    p.stop = take();
    GPUFV_CUDA_CHECK(cudaEventRecord(p.start, stream));
    pending_.push_back(p);
    return int(pending_.size()) - 1;
}


void end(const int slot, cudaStream_t stream)
{
    GPUFV_CUDA_CHECK(cudaEventRecord(pending_[slot].stop, stream));

    // Bound the pending events (one synchronisation per 8192 launches)
    if (pending_.size() >= 8192)
    {
        drain();
    }
}


std::string report(const double nSteps)
{
    if (!enabled())
    {
        return std::string();
    }
    drain();

    // Merge the lambdas that share a short name (template instances)
    std::map<std::string, Totals> byName;
    double total = 0;
    for (const auto& kv : totals_)
    {
        Totals& t = byName[shortName(kv.first)];
        t.ms += kv.second.ms;
        t.calls += kv.second.calls;
        total += kv.second.ms;
    }
    totals_.clear();

    std::vector<std::pair<std::string, Totals>> rows(byName.begin(), byName.end());
    std::sort
    (
        rows.begin(), rows.end(),
        [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; }
    );

    const double n = nSteps > 0 ? nSteps : 1;
    std::string out;
    char line[512];
    std::snprintf
    (
        line, sizeof(line), "%-64s %8s %7s %8s %6s\n",
        "kernel (parallelFor lambda, per step)", "GPU ms", "calls", "us/call",
        "share"
    );
    out += line;
    // GPUFV_KERNEL_TIMING_ROWS: rows listed (default 50)
    std::size_t maxRows = 50;
    if (const char* e = std::getenv("GPUFV_KERNEL_TIMING_ROWS"))
    {
        maxRows = std::strtoul(e, nullptr, 10);
    }
    const std::size_t nRows = std::min<std::size_t>(rows.size(), maxRows);
    for (std::size_t r = 0; r < nRows; r++)
    {
        const Totals& t = rows[r].second;
        std::snprintf
        (
            line, sizeof(line), "%-64.64s %8.3f %7.1f %8.1f %5.1f%%\n",
            rows[r].first.c_str(), t.ms/n, t.calls/n,
            t.calls ? 1000*t.ms/t.calls : 0.0, total > 0 ? 100*t.ms/total : 0.0
        );
        out += line;
    }
    std::snprintf
    (
        line, sizeof(line), "%-64s %8.3f   (%zu kernels, %zu shown)\n",
        "total timed", total/n, rows.size(), nRows
    );
    out += line;
    return out;
}

} // namespace kernelTiming
} // namespace gpufv

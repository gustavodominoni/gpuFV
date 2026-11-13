// Device memory for operator results that are released between their uses
// (Engine::releaseField): chunks with a best-fit free list, so the results of
// one part of a time step reuse the memory of another part's.

#pragma once

#include <algorithm>
#include <cstddef>
#include <map>
#include <memory>
#include <vector>

#include "device/DeviceBuffer.hpp"
#include "gpufv/Types.hpp"

namespace gpufv
{

class FieldArena
{
    struct Chunk
    {
        DeviceBuffer<scalar> buf;
        std::map<std::size_t, std::size_t> free;  //!< offset -> length
    };

    std::vector<std::unique_ptr<Chunk>> chunks_;
    std::size_t chunkSize_ = 0;

public:

    //- New chunks hold at least n scalars
    void setChunkSize(const std::size_t n)
    {
        chunkSize_ = n;
    }

    //- n scalars: the smallest free block that fits, else a new chunk
    scalar* acquire(const std::size_t n)
    {
        Chunk* best = nullptr;
        std::size_t bestOff = 0, bestLen = 0;
        for (const std::unique_ptr<Chunk>& c : chunks_)
        {
            for (const auto& b : c->free)
            {
                if (b.second >= n && (!best || b.second < bestLen))
                {
                    best = c.get();
                    bestOff = b.first;
                    bestLen = b.second;
                }
            }
        }
        if (!best)
        {
            const DeviceBucketScope bucketScope(DeviceBucket::fields);
            auto c = std::make_unique<Chunk>();
            c->buf.resize(std::max(n, chunkSize_));
            c->free[0] = c->buf.size();
            best = c.get();
            bestOff = 0;
            bestLen = c->buf.size();
            chunks_.push_back(std::move(c));
        }
        best->free.erase(bestOff);
        if (bestLen > n)
        {
            best->free[bestOff + n] = bestLen - n;
        }
        return best->buf.data() + bestOff;
    }

    //- Give n scalars at p back (p from acquire)
    void release(const scalar* p, const std::size_t n)
    {
        for (const std::unique_ptr<Chunk>& c : chunks_)
        {
            const scalar* base = c->buf.data();
            if (p < base || p >= base + c->buf.size())
            {
                continue;
            }
            std::size_t off = std::size_t(p - base);
            std::size_t len = n;
            auto next = c->free.lower_bound(off);
            if (next != c->free.end() && next->first == off + len)
            {
                len += next->second;
                next = c->free.erase(next);
            }
            if (next != c->free.begin())
            {
                auto prev = std::prev(next);
                if (prev->first + prev->second == off)
                {
                    off = prev->first;
                    len += prev->second;
                    c->free.erase(prev);
                }
            }
            c->free[off] = len;
            return;
        }
    }

    void clear()
    {
        chunks_.clear();
    }

    std::size_t bytes() const
    {
        std::size_t b = 0;
        for (const std::unique_ptr<Chunk>& c : chunks_)
        {
            b += c->buf.bytes();
        }
        return b;
    }
};

} // namespace gpufv

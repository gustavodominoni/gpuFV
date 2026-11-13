// RAII device memory buffer with global allocation accounting.

#pragma once

#include <atomic>
#include <cstddef>
#include <utility>

#include "device/Cuda.hpp"

namespace gpufv
{

//- What a device buffer is for, for the memory report: the bucket current
//  when it was allocated (DeviceBucketScope; the innermost scope counts)
enum class DeviceBucket : int
{
    other = 0,
    mesh,
    fields,
    boundaryConditions,
    matrices,
    multigrid,
    rays,
    scratch,
    count
};

inline const char* deviceBucketName(const int b)
{
    static const char* const names[] =
    {
        "other", "mesh", "fields", "boundaryConditions", "matrices",
        "multigrid", "rays", "scratch"
    };
    return (b >= 0 && b < int(DeviceBucket::count)) ? names[b] : "?";
}

//- Process-wide device allocation statistics
struct DeviceAllocationStats
{
    //- Bytes held, by DeviceBucket
    static std::atomic<std::size_t>& bucketBytes(const int b)
    {
        static std::atomic<std::size_t> a[int(DeviceBucket::count)];
        return a[b];
    }

    //- The bucket of this thread's next allocations
    static int& currentBucket()
    {
        static thread_local int c = 0;
        return c;
    }

    static std::atomic<std::size_t>& bytes()
    {
        static std::atomic<std::size_t> b{0};
        return b;
    }

    static std::atomic<std::size_t>& count()
    {
        static std::atomic<std::size_t> c{0};
        return c;
    }
};


//- Allocations in this scope count for bucket b (accounting only)
class DeviceBucketScope
{
    int previous_;

public:

    explicit DeviceBucketScope(const DeviceBucket b)
    :
        previous_(DeviceAllocationStats::currentBucket())
    {
        DeviceAllocationStats::currentBucket() = int(b);
    }

    DeviceBucketScope(const DeviceBucketScope&) = delete;
    DeviceBucketScope& operator=(const DeviceBucketScope&) = delete;

    ~DeviceBucketScope()
    {
        DeviceAllocationStats::currentBucket() = previous_;
    }
};


template<class T>
class DeviceBuffer
{
    T* ptr_ = nullptr;
    std::size_t size_ = 0;
    int bucket_ = 0;
    bool owned_ = true;

public:

    DeviceBuffer() = default;

    explicit DeviceBuffer(const std::size_t n)
    {
        resize(n);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
    :
        ptr_(std::exchange(other.ptr_, nullptr)),
        size_(std::exchange(other.size_, 0)),
        bucket_(other.bucket_),
        owned_(std::exchange(other.owned_, true))
    {}

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept
    {
        if (this != &other)
        {
            release();
            ptr_ = std::exchange(other.ptr_, nullptr);
            size_ = std::exchange(other.size_, 0);
            bucket_ = other.bucket_;
            owned_ = std::exchange(other.owned_, true);
        }
        return *this;
    }

    ~DeviceBuffer()
    {
        release();
    }

    //- Reallocate to n elements (contents are not preserved)
    void resize(const std::size_t n)
    {
        if (n == size_)
        {
            return;
        }
        release();
        if (n)
        {
            GPUFV_CUDA_CHECK(cudaMalloc(&ptr_, n*sizeof(T)));
            size_ = n;
            bucket_ = DeviceAllocationStats::currentBucket();
            DeviceAllocationStats::bytes() += bytes();
            DeviceAllocationStats::bucketBytes(bucket_) += bytes();
            DeviceAllocationStats::count()++;
        }
    }

    void release() noexcept
    {
        if (ptr_)
        {
            if (owned_)
            {
                cudaFree(ptr_);
                DeviceAllocationStats::bytes() -= bytes();
                DeviceAllocationStats::bucketBytes(bucket_) -= bytes();
            }
            ptr_ = nullptr;
            size_ = 0;
            owned_ = true;
        }
    }

    //- Become a view of n elements at p, memory owned elsewhere (an arena):
    //  release() and the destructor then only forget it
    void view(T* p, const std::size_t n) noexcept
    {
        release();
        ptr_ = p;
        size_ = n;
        owned_ = false;
    }

    bool owned() const noexcept
    {
        return owned_;
    }

    //- Resize to n and copy n elements from the host
    void upload(const T* host, const std::size_t n)
    {
        resize(n);
        if (n)
        {
            GPUFV_CUDA_CHECK
            (
                cudaMemcpy(ptr_, host, n*sizeof(T), cudaMemcpyHostToDevice)
            );
        }
    }

    //- Copy all elements to the host
    void download(T* host) const
    {
        if (size_)
        {
            GPUFV_CUDA_CHECK
            (
                cudaMemcpy(host, ptr_, bytes(), cudaMemcpyDeviceToHost)
            );
        }
    }

    void setZero(cudaStream_t stream = nullptr)
    {
        if (size_)
        {
            GPUFV_CUDA_CHECK(cudaMemsetAsync(ptr_, 0, bytes(), stream));
        }
    }

    T* data() noexcept
    {
        return ptr_;
    }

    const T* data() const noexcept
    {
        return ptr_;
    }

    std::size_t size() const noexcept
    {
        return size_;
    }

    std::size_t bytes() const noexcept
    {
        return size_*sizeof(T);
    }

    bool empty() const noexcept
    {
        return size_ == 0;
    }
};


//- Page-locked host memory for small device-to-host readbacks (residuals,
//  maxima): a copy into pageable memory goes through a staging buffer and
//  costs more per synchronisation. Grows only (cudaFreeHost synchronises).
template<class T>
class PinnedBuffer
{
    T* ptr_ = nullptr;
    std::size_t size_ = 0;

public:

    PinnedBuffer() = default;

    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    PinnedBuffer(PinnedBuffer&& other) noexcept
    :
        ptr_(std::exchange(other.ptr_, nullptr)),
        size_(std::exchange(other.size_, 0))
    {}

    PinnedBuffer& operator=(PinnedBuffer&& other) noexcept
    {
        if (this != &other)
        {
            release();
            ptr_ = std::exchange(other.ptr_, nullptr);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }

    ~PinnedBuffer()
    {
        release();
    }

    //- At least n elements (contents are not preserved when it grows)
    void reserve(const std::size_t n)
    {
        if (n <= size_)
        {
            return;
        }
        release();
        GPUFV_CUDA_CHECK(cudaMallocHost(&ptr_, n*sizeof(T)));
        size_ = n;
    }

    void release() noexcept
    {
        if (ptr_)
        {
            cudaFreeHost(ptr_);
            ptr_ = nullptr;
            size_ = 0;
        }
    }

    T* data() noexcept
    {
        return ptr_;
    }

    const T* data() const noexcept
    {
        return ptr_;
    }
};

} // namespace gpufv

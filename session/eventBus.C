#include "eventBus.H"

#include <chrono>
#include <ctime>
#include <vector>

namespace Foam
{
namespace gpuFV
{

double unixTime()
{
    using namespace std::chrono;
    return duration<double>(system_clock::now().time_since_epoch()).count();
}


std::string isoTime()
{
    const std::time_t t = std::time(nullptr);
    std::tm tm;
    gmtime_r(&t, &tm);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}


void EventBus::openFile(const std::string& path)
{
    std::lock_guard<std::mutex> lock(mutex_);
    file_.close();
    file_.open(path, std::ios::out | std::ios::app);
    filePath_ = file_ ? path : std::string();
}


void EventBus::closeFile()
{
    std::lock_guard<std::mutex> lock(mutex_);
    file_.close();
    filePath_.clear();
}


int EventBus::subscribe(const Callback callback, void* userData)
{
    std::lock_guard<std::mutex> lock(mutex_);
    const int id = nextId_++;
    subscribers_[id] = {callback, userData};
    return id;
}


bool EventBus::unsubscribe(const int id)
{
    std::lock_guard<std::mutex> lock(mutex_);
    return subscribers_.erase(id) > 0;
}


void EventBus::emit(const std::string& type, json payload)
{
    std::vector<std::pair<Callback, void*>> targets;
    std::string text;

    {
        std::lock_guard<std::mutex> lock(mutex_);

        json event =
        {
            {"schema", "gpufv.event/1"},
            {"seq", ++seq_},
            {"type", type},
            {"wall_time", unixTime()}
        };
        if (payload.is_object())
        {
            event.update(payload);
        }

        text = event.dump();

        if (file_)
        {
            file_ << text << '\n';
            file_.flush();
        }

        for (const auto& entry : subscribers_)
        {
            targets.push_back(entry.second);
        }
    }

    // Call back outside the lock so callbacks may use the API
    for (const auto& target : targets)
    {
        target.first(text.c_str(), target.second);
    }
}


long long EventBus::count() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return seq_;
}

} // namespace gpuFV
} // namespace Foam

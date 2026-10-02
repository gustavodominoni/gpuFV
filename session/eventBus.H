/*---------------------------------------------------------------------------*\
    gpuFV session layer

Class
    gpuFV::EventBus

Description
    Structured event stream of a session. Every event is one JSON object
    with the common fields

        schema    "gpufv.event/1"
        seq       sequence number (starts at 1)
        type      event type
        wall_time Unix time in seconds

    plus type-specific fields (see schemas/events.json). Events go to the
    optional events.jsonl file and to all subscribed callbacks.

\*---------------------------------------------------------------------------*/

#ifndef gpuFVEventBus_H
#define gpuFVEventBus_H

#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <utility>

#include <nlohmann/json.hpp>

namespace Foam
{
namespace gpuFV
{

using json = nlohmann::json;

class EventBus
{
public:

    using Callback = void (*)(const char* eventJson, void* userData);

private:

    mutable std::mutex mutex_;
    std::map<int, std::pair<Callback, void*>> subscribers_;
    int nextId_ = 1;
    long long seq_ = 0;
    std::ofstream file_;
    std::string filePath_;

public:

    //- Start appending events to a JSON-lines file
    void openFile(const std::string& path);

    void closeFile();

    const std::string& filePath() const
    {
        return filePath_;
    }

    int subscribe(Callback callback, void* userData);

    bool unsubscribe(int id);

    //- Emit an event; payload must be a JSON object
    void emit(const std::string& type, json payload = json::object());

    long long count() const;
};

//- Current Unix time in seconds
double unixTime();

//- Current UTC time as ISO 8601 text
std::string isoTime();

} // namespace gpuFV
} // namespace Foam

#endif

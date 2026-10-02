/*---------------------------------------------------------------------------*\
    gpuFV session layer

Class
    gpuFV::CommandChannel

Description
    Out-of-process command input: a JSON-lines file that clients append to,
    one command object per line, e.g.

        {"id": "42", "command": "pause"}

    The session polls the file at step boundaries and processes only lines
    appended after the session started. Incomplete last lines are left for
    the next poll.

\*---------------------------------------------------------------------------*/

#ifndef gpuFVCommandChannel_H
#define gpuFVCommandChannel_H

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace Foam
{
namespace gpuFV
{

class CommandChannel
{
    std::string path_;
    long long offset_ = 0;

public:

    //- Use the given file; creates it if needed and skips existing content
    void open(const std::string& path);

    bool isOpen() const
    {
        return !path_.empty();
    }

    const std::string& path() const
    {
        return path_;
    }

    //- New commands since the last poll. Lines that are not valid JSON
    //  objects are returned as {"invalid": "<line>"}.
    std::vector<nlohmann::json> poll();
};

} // namespace gpuFV
} // namespace Foam

#endif

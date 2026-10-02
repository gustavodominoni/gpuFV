#include "commandChannel.H"

#include <fstream>
#include <sys/stat.h>

namespace Foam
{
namespace gpuFV
{

void CommandChannel::open(const std::string& path)
{
    path_ = path;

    // Create the file if it does not exist, without truncating it
    std::ofstream touch(path_, std::ios::app);
    touch.close();

    struct stat st;
    offset_ = (::stat(path_.c_str(), &st) == 0) ? st.st_size : 0;
}


std::vector<nlohmann::json> CommandChannel::poll()
{
    std::vector<nlohmann::json> commands;

    if (path_.empty())
    {
        return commands;
    }

    struct stat st;
    if (::stat(path_.c_str(), &st) != 0)
    {
        return commands;
    }

    if (st.st_size < offset_)
    {
        // The file was truncated or replaced: start again from its start
        offset_ = 0;
    }
    if (st.st_size == offset_)
    {
        return commands;
    }

    std::ifstream in(path_, std::ios::binary);
    in.seekg(offset_);
    std::string chunk
    (
        static_cast<std::size_t>(st.st_size - offset_), '\0'
    );
    in.read(&chunk[0], chunk.size());
    chunk.resize(static_cast<std::size_t>(in.gcount()));

    // Consume complete lines only
    const std::size_t lastNewline = chunk.rfind('\n');
    if (lastNewline == std::string::npos)
    {
        return commands;
    }
    offset_ += static_cast<long long>(lastNewline + 1);

    std::size_t begin = 0;
    while (begin <= lastNewline)
    {
        const std::size_t end = chunk.find('\n', begin);
        std::string line = chunk.substr(begin, end - begin);
        begin = end + 1;

        // Trim whitespace and carriage returns
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos)
        {
            continue;
        }
        line = line.substr(first, line.find_last_not_of(" \t\r") - first + 1);

        nlohmann::json command =
            nlohmann::json::parse(line, nullptr, false);

        if (command.is_discarded() || !command.is_object())
        {
            commands.push_back({{"invalid", line}});
        }
        else
        {
            commands.push_back(std::move(command));
        }
    }

    return commands;
}

} // namespace gpuFV
} // namespace Foam

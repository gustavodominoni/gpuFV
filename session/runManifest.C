#include "runManifest.H"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <vector>

namespace fs = std::filesystem;

namespace Foam
{
namespace gpuFV
{

void RunManifest::create(const std::string& caseDir)
{
    const std::time_t t = std::time(nullptr);
    std::tm tm;
    localtime_r(&t, &tm);
    char stamp[32];
    std::strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", &tm);

    const fs::path runs = fs::path(caseDir)/"gpuFV"/"runs";
    fs::create_directories(runs);

    // Unique id even when two runs start within the same second
    std::string id = stamp;
    for (int n = 2; fs::exists(runs/id); n++)
    {
        id = std::string(stamp) + "-" + std::to_string(n);
    }

    fs::create_directories(runs/id);
    id_ = id;
    dir_ = (runs/id).string();
    doc_["schema"] = "gpufv.run/1";
    doc_["id"] = id_;
}


void RunManifest::write() const
{
    if (dir_.empty())
    {
        return;
    }

    const fs::path target = fs::path(dir_)/"run.json";
    const fs::path tmp = fs::path(dir_)/"run.json.tmp";
    {
        std::ofstream out(tmp);
        out << doc_.dump(2) << '\n';
    }
    fs::rename(tmp, target);
}


namespace
{

void fnv1a(std::uint64_t& h, const char* data, const std::size_t n)
{
    for (std::size_t i = 0; i < n; i++)
    {
        h ^= static_cast<unsigned char>(data[i]);
        h *= 1099511628211ull;
    }
}

void hashFile(std::uint64_t& h, const fs::path& file, const fs::path& base)
{
    const std::string rel = fs::relative(file, base).generic_string();
    fnv1a(h, rel.data(), rel.size() + 1);

    std::ifstream in(file, std::ios::binary);
    std::vector<char> buf(1 << 20);
    while (in)
    {
        in.read(buf.data(), buf.size());
        fnv1a(h, buf.data(), static_cast<std::size_t>(in.gcount()));
    }
}

void hashDir
(
    std::uint64_t& h,
    const fs::path& dir,
    const fs::path& base,
    const bool skipPolyMeshBulk
)
{
    if (!fs::is_directory(dir))
    {
        return;
    }

    std::vector<fs::path> files;
    for (const auto& entry : fs::recursive_directory_iterator(dir))
    {
        if (!entry.is_regular_file())
        {
            continue;
        }
        const fs::path& p = entry.path();
        if
        (
            skipPolyMeshBulk
         && p.parent_path().filename() == "polyMesh"
         && p.filename() != "boundary"
        )
        {
            continue;
        }
        files.push_back(p);
    }
    std::sort(files.begin(), files.end());

    for (const fs::path& f : files)
    {
        hashFile(h, f, base);
    }
}

} // namespace


std::string caseHash(const std::string& caseDir, const std::string& startTime)
{
    std::uint64_t h = 1469598103934665603ull;
    const fs::path base(caseDir);

    hashDir(h, base/"system", base, false);
    hashDir(h, base/"constant", base, true);
    hashDir(h, base/startTime, base, false);

    char hex[32];
    std::snprintf(hex, sizeof(hex), "fnv1a64:%016llx",
                  static_cast<unsigned long long>(h));
    return hex;
}

} // namespace gpuFV
} // namespace Foam

/*---------------------------------------------------------------------------*\
    gpuFV session layer

Class
    gpuFV::RunManifest

Description
    The record of one run: <case>/gpuFV/runs/<id>/run.json, rewritten
    atomically whenever it changes (load, initialize, writes, finish). The
    run's events.jsonl lives in the same directory. A run history or
    comparison view only needs to read these files.

\*---------------------------------------------------------------------------*/

#ifndef gpuFVRunManifest_H
#define gpuFVRunManifest_H

#include <string>

#include <nlohmann/json.hpp>

namespace Foam
{
namespace gpuFV
{

class RunManifest
{
    std::string id_;
    std::string dir_;
    nlohmann::json doc_ = nlohmann::json::object();

public:

    //- Create <caseDir>/gpuFV/runs/<id>/ with a new timestamp id
    void create(const std::string& caseDir);

    bool created() const
    {
        return !dir_.empty();
    }

    const std::string& id() const
    {
        return id_;
    }

    const std::string& dir() const
    {
        return dir_;
    }

    nlohmann::json& doc()
    {
        return doc_;
    }

    const nlohmann::json& doc() const
    {
        return doc_;
    }

    //- Write run.json (via a temporary file and rename)
    void write() const;
};

//- FNV-1a 64-bit hash of the case inputs: system/, constant/ (polyMesh
//  only its boundary file) and the start-time directory, as hex text
std::string caseHash(const std::string& caseDir, const std::string& startTime);

} // namespace gpuFV
} // namespace Foam

#endif

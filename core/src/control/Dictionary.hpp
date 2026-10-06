// OpenFOAM dictionary text, the subset gpuFV's control dictionaries use.
//
// Entries are "keyword tokens;" or "keyword { entries }"; a keyword may be a
// quoted regular expression. Lookups follow OpenFOAM's dictionary rules:
// the exact keyword first, then the regular-expression keywords, the most
// recently defined first. The session writes the dictionaries OpenFOAM has
// read, so #-directives and $-substitutions are already expanded; they are
// refused here.

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "gpufv/Types.hpp"

namespace gpufv
{

class Dictionary
{
public:

    struct Entry
    {
        std::string keyword;
        bool pattern = false;

        //- Tokens of a primitive entry
        std::vector<std::string> tokens;

        //- Contents of a dictionary entry
        std::shared_ptr<Dictionary> dict;

        bool isDict() const
        {
            return bool(dict);
        }
    };

private:

    //- Scoped name for messages, e.g. "solvers/p_rgh"
    std::string name_;

    std::vector<Entry> entries_;

    //- The entry or an ErrorCode::notFound error
    const Entry& entry(const std::string& keyword, bool patternMatch) const;

    //- The single token of a primitive entry
    const std::string& token(const std::string& keyword) const;

public:

    Dictionary() = default;

    explicit Dictionary(std::string name)
    :
        name_(std::move(name))
    {}

    //- Parse dictionary contents (without enclosing braces); name is
    //  used in error messages
    static Dictionary parse(const std::string& text, const std::string& name);

    const std::string& name() const
    {
        return name_;
    }

    const std::vector<Entry>& entries() const
    {
        return entries_;
    }

    //- Add an entry, replacing one with the same keyword
    void add(Entry e);

    //- OpenFOAM's lookupEntryPtr(keyword, false, patternMatch), or null
    const Entry* findEntry
    (
        const std::string& keyword,
        bool patternMatch = true
    ) const;

    bool found(const std::string& keyword, bool patternMatch = true) const
    {
        return findEntry(keyword, patternMatch) != nullptr;
    }

    //- The sub-dictionary (ErrorCode::notFound if absent, invalidArgument
    //  if not a dictionary)
    const Dictionary& subDict(const std::string& keyword) const;

    //- The word of a primitive entry with one token
    std::string lookupWord(const std::string& keyword) const;

    //- The word of a primitive entry, or the "keyword" word inside a
    //  dictionary entry of the same name (OpenFOAM's handling of
    //  "preconditioner" and "smoother" entries)
    std::string lookupWordOrDictWord(const std::string& keyword) const;

    scalar scalarOrDefault(const std::string& keyword, scalar deflt) const;

    label labelOrDefault(const std::string& keyword, label deflt) const;

    std::string wordOrDefault
    (
        const std::string& keyword,
        const std::string& deflt
    ) const;

    //- Read a label if present
    bool readIfPresent(const std::string& keyword, label& value) const;

    //- The contents in OpenFOAM syntax
    std::string str(int indent = 0) const;
};

} // namespace gpufv

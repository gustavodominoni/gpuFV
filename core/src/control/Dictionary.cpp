#include "control/Dictionary.hpp"

#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <regex>

#include "gpufv/Error.hpp"

namespace gpufv
{

namespace
{

struct Token
{
    std::string text;
    bool quoted = false;
    bool punct = false;   //!< one of { } ;
};


[[noreturn]] void parseError(const std::string& name, const std::string& what)
{
    throw Error
    (
        ErrorCode::invalidArgument,
        "dictionary " + name + ": " + what
    );
}


std::vector<Token> tokenize(const std::string& s, const std::string& name)
{
    std::vector<Token> tokens;
    std::size_t i = 0;
    const std::size_t n = s.size();

    while (i < n)
    {
        const char c = s[i];
        if (std::isspace(static_cast<unsigned char>(c)))
        {
            i++;
        }
        else if (c == '/' && i + 1 < n && s[i + 1] == '/')
        {
            while (i < n && s[i] != '\n')
            {
                i++;
            }
        }
        else if (c == '/' && i + 1 < n && s[i + 1] == '*')
        {
            const std::size_t end = s.find("*/", i + 2);
            if (end == std::string::npos)
            {
                parseError(name, "unterminated comment");
            }
            i = end + 2;
        }
        else if (c == '{' || c == '}' || c == ';')
        {
            tokens.push_back({std::string(1, c), false, true});
            i++;
        }
        else if (c == '"')
        {
            std::string t;
            i++;
            while (i < n && s[i] != '"')
            {
                if (s[i] == '\\' && i + 1 < n)
                {
                    i++;
                }
                t += s[i++];
            }
            if (i == n)
            {
                parseError(name, "unterminated string");
            }
            i++;
            tokens.push_back({t, true, false});
        }
        else
        {
            std::string t;
            int depth = 0;
            while (i < n)
            {
                const char d = s[i];
                if (d == '(')
                {
                    depth++;
                }
                else if (d == ')')
                {
                    depth--;
                }
                else if
                (
                    depth <= 0
                 && (
                        std::isspace(static_cast<unsigned char>(d))
                     || d == '{' || d == '}' || d == ';' || d == '"'
                    )
                )
                {
                    break;
                }
                t += d;
                i++;
            }
            if (t[0] == '#' || t[0] == '$')
            {
                parseError
                (
                    name,
                    "directive or substitution '" + t + "' is not expanded"
                );
            }
            tokens.push_back({t, false, false});
        }
    }
    return tokens;
}


void parseEntries
(
    Dictionary& dict,
    const std::vector<Token>& tokens,
    std::size_t& i,
    const bool nested
)
{
    while (i < tokens.size())
    {
        const Token& key = tokens[i];
        if (key.punct)
        {
            if (key.text == "}" && nested)
            {
                i++;
                return;
            }
            if (key.text == ";")
            {
                i++;
                continue;
            }
            parseError(dict.name(), "unexpected '" + key.text + "'");
        }
        i++;

        Dictionary::Entry e;
        e.keyword = key.text;
        e.pattern = key.quoted;

        if (i < tokens.size() && tokens[i].punct && tokens[i].text == "{")
        {
            i++;
            e.dict = std::make_shared<Dictionary>(dict.name() + '/' + e.keyword);
            parseEntries(*e.dict, tokens, i, true);
        }
        else
        {
            while (i < tokens.size() && !(tokens[i].punct && tokens[i].text == ";"))
            {
                if (tokens[i].punct)
                {
                    parseError
                    (
                        dict.name(),
                        "unexpected '" + tokens[i].text + "' in entry "
                      + e.keyword
                    );
                }
                e.tokens.push_back(tokens[i].text);
                i++;
            }
            if (i == tokens.size())
            {
                parseError(dict.name(), "entry " + e.keyword + " has no ';'");
            }
            i++;
        }
        dict.add(std::move(e));
    }

    if (nested)
    {
        parseError(dict.name(), "missing '}'");
    }
}

} // namespace


Dictionary Dictionary::parse(const std::string& text, const std::string& name)
{
    Dictionary dict(name);
    const std::vector<Token> tokens = tokenize(text, name);
    std::size_t i = 0;
    parseEntries(dict, tokens, i, false);
    return dict;
}


void Dictionary::add(Entry e)
{
    for (Entry& existing : entries_)
    {
        if (existing.keyword == e.keyword && existing.pattern == e.pattern)
        {
            existing = std::move(e);
            return;
        }
    }
    entries_.push_back(std::move(e));
}


const Dictionary::Entry* Dictionary::findEntry
(
    const std::string& keyword,
    const bool patternMatch
) const
{
    for (const Entry& e : entries_)
    {
        if (!e.pattern && e.keyword == keyword)
        {
            return &e;
        }
    }
    if (patternMatch)
    {
        for (auto it = entries_.rbegin(); it != entries_.rend(); ++it)
        {
            if
            (
                it->pattern
             && std::regex_match
                (
                    keyword,
                    std::regex(it->keyword, std::regex::extended)
                )
            )
            {
                return &*it;
            }
        }
    }
    return nullptr;
}


const Dictionary::Entry& Dictionary::entry
(
    const std::string& keyword,
    const bool patternMatch
) const
{
    const Entry* e = findEntry(keyword, patternMatch);
    if (!e)
    {
        throw Error
        (
            ErrorCode::notFound,
            "keyword " + keyword + " is undefined in dictionary " + name_
        );
    }
    return *e;
}


const std::string& Dictionary::token(const std::string& keyword) const
{
    const Entry& e = entry(keyword, false);
    if (e.isDict() || e.tokens.size() != 1)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "entry " + keyword + " in dictionary " + name_
          + " is not a single value"
        );
    }
    return e.tokens[0];
}


const Dictionary& Dictionary::subDict(const std::string& keyword) const
{
    const Entry& e = entry(keyword, true);
    if (!e.isDict())
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "entry " + keyword + " in dictionary " + name_
          + " is not a dictionary"
        );
    }
    return *e.dict;
}


std::string Dictionary::lookupWord(const std::string& keyword) const
{
    return token(keyword);
}


std::string Dictionary::lookupWordOrDictWord(const std::string& keyword) const
{
    const Entry& e = entry(keyword, false);
    if (e.isDict())
    {
        return e.dict->lookupWord(keyword);
    }
    if (e.tokens.empty())
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "entry " + keyword + " in dictionary " + name_ + " is empty"
        );
    }
    return e.tokens[0];
}


scalar Dictionary::scalarOrDefault
(
    const std::string& keyword,
    const scalar deflt
) const
{
    if (!findEntry(keyword, false))
    {
        return deflt;
    }
    const std::string& t = token(keyword);
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(t.c_str(), &end);
    if (end == t.c_str() || *end || errno)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "entry " + keyword + " in dictionary " + name_
          + ": expected a number, found " + t
        );
    }
    return v;
}


label Dictionary::labelOrDefault
(
    const std::string& keyword,
    const label deflt
) const
{
    label v = deflt;
    readIfPresent(keyword, v);
    return v;
}


bool Dictionary::readIfPresent(const std::string& keyword, label& value) const
{
    if (!findEntry(keyword, false))
    {
        return false;
    }
    const std::string& t = token(keyword);
    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(t.c_str(), &end, 10);
    if (end == t.c_str() || *end || errno || v != long(label(v)))
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "entry " + keyword + " in dictionary " + name_
          + ": expected an integer, found " + t
        );
    }
    value = label(v);
    return true;
}


std::string Dictionary::wordOrDefault
(
    const std::string& keyword,
    const std::string& deflt
) const
{
    return findEntry(keyword, false) ? token(keyword) : deflt;
}


std::string Dictionary::str(const int indent) const
{
    const std::string pad(indent, ' ');
    std::string s;
    for (const Entry& e : entries_)
    {
        const std::string key = e.pattern ? '"' + e.keyword + '"' : e.keyword;
        if (e.isDict())
        {
            s += pad + key + "\n" + pad + "{\n" + e.dict->str(indent + 4)
              + pad + "}\n";
        }
        else
        {
            s += pad + key;
            for (const std::string& t : e.tokens)
            {
                s += ' ' + t;
            }
            s += ";\n";
        }
    }
    return s;
}

} // namespace gpufv

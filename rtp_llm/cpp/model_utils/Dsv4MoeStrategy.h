#pragma once

#include <string>
#include <string_view>

namespace rtp_llm {

// Python startup normalization handles any legacy DSv4 environment aliases; the
// engine only needs whitespace trimming and an empty-to-"auto" fallback.
inline std::string normalizeMoeStrategy(std::string_view requested) {
    const auto first = requested.find_first_not_of(" \t\n\r\f\v");
    if (first == std::string_view::npos) {
        return "auto";
    }
    const auto trimmed = requested.substr(first, requested.find_last_not_of(" \t\n\r\f\v") - first + 1);
    return std::string(trimmed);
}

}  // namespace rtp_llm

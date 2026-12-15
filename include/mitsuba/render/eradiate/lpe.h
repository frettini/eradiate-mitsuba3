#pragma once

#include <mitsuba/render/fwd.h>
#include <map>
#include <string>
#include <vector>

NAMESPACE_BEGIN(mitsuba)

/**
 * \brief Symbols of a light path, read from the emitter.
 *
 * Represent the symbol of the various events. Null BSDF events and periodic
 * boundary crossings push nothing.
 */
enum class PathSymbol : uint32_t {
    /// Camera sensor
    C = 0,
    /// Emitter (Light)
    L = 1,
    /// Non-null Surface Event
    S = 2,
    /// Medium Event (Volume)
    V = 3,
    /// First tagged event symbol (\ref LPETables::tagged_events)
    FirstTag = 4
};

MI_DECLARE_ENUM_OPERATORS(PathSymbol)

/// Largest number of DFA states \ref lpe_compile builds before throwing.
constexpr uint32_t LPE_MAX_STATES = 1u << 16;

/// Largest repetition count in {m,n}.
constexpr uint32_t LPE_MAX_REPEAT = 32;

/// Plain DFA tables over \ref PathSymbol, uploaded by \ref PathMatcher.
struct LPETables {
    /// Transitions, indexed by [state * n_symbols + symbol].
    std::vector<uint32_t> next_state;

    /// Accept bitmask per state, bit \c i for pattern \c i.
    std::vector<uint32_t> accept_mask;

    /// State before any symbol is read.
    uint32_t start_state = 0;

    /// Number of symbols, base \ref PathSymbols + tagged events.
    uint32_t n_symbols = 0;

    /**
     * Symbol of each tagged event named in some pattern.
     * (base symbol, tag name) e.g. (PathSymbol::S, "leaf").
     * Numbered from PathSymbol::FirstTag in order of first appearance.
     */
    std::map<std::pair<uint32_t, std::string>, uint32_t> tagged_events;
};

/**
 * \brief Compile light path expressions into one minimal shared DFA.
 *
 * Patterns read from the camera to the light (<tt>C ... L</tt>).
 * Syntax supports:
 *
 * - \ref PathSymbol (e.g. "S"): an event, any tag,
 *
 * - <tt><S,tag></tt>: an event tagged \c tag,
 *
 * - <tt><S,^tag></tt>: an event with any tag except \c tag,
 *
 * - <tt>.</tt>: any event,
 *
 * - <tt>[ab...]</tt>: one event matching any of the listed events,
 *
 * - <tt>[^ab...]</tt>: one event, of any type, matching none of them,
 *
 * - concatenation, alternation <tt>|</tt>, grouping <tt>()</tt>,
 *
 * - repetition <tt>* + ?</tt>, counting <tt>{m} {m,} {m,n}</tt>.
 *
 * Each event is one symbol. A pair of base symbol and tag is treated as a
 * separate symbol (listed in \ref LPETables::tagged_events).
 * Tag names are not checked against the scene at compilation, only in
 * \ref PathMatcher::bind.
 *
 * \param patterns    At most 32 patterns, bit \c i of the accept mask is
 *                    pattern \c i.
 * \param reverse     Match the reversed paths (<tt>L ... C</tt>).
 */
extern MI_EXPORT_LIB LPETables lpe_compile(const std::vector<std::string> &patterns,
                                           bool reverse = false);

/**
 * \brief Throw if \c pattern is not a valid light path expression.
 *
 * Only checks the syntax. The number of states depends on the direction and on
 * the patterns it is compiled with, it is checked by \ref lpe_compile.
 */
extern MI_EXPORT_LIB void lpe_check(const std::string &pattern);

NAMESPACE_END(mitsuba)

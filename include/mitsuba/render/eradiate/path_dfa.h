#pragma once

#include <mitsuba/core/object.h>
#include <mitsuba/render/fwd.h>
#include <drjit/dynamic.h>
#include <algorithm>
#include <unordered_map>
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
    /// Indices above FirstTag represent tag symbol events
    FirstTag = 4
};

MI_DECLARE_ENUM_OPERATORS(PathSymbol)

/**
 * \brief What one consumer of a \ref PathDFA (accumulator, AOV, ...)
 * records, independent of the consumer's type.
 */
struct PathQuery {
    uint32_t min_depth = 0;
    uint32_t max_depth = (uint32_t) -1;
    /// Tested before the segment's end event instead of after the event.
    bool segment = false;
};

/**
 * \brief Deterministic finite automaton over \ref PathSymbol.
 *
 * One automaton tracks all the queries of an integrator. Each lane carries a state, updated with \ref advance. Bit \c i of
 * \ref accepts is set when query \c i records in that state.
 */
template <typename Float, typename Spectrum>
struct PathDFA {
    MI_IMPORT_TYPES()
    using UInt32Storage = DynamicBuffer<UInt32>;

    /// Transitions, indexed by <tt>state * n_symbols + symbol</tt>.
    UInt32Storage next_state;
    /// Accept bitmask per state, bit \c i for query \c i.
    UInt32Storage accept_mask;
    uint32_t start_state = 0;
    uint32_t n_symbols = 0;

    UInt32 advance(const UInt32 &state, const UInt32 &symbol, Mask active) const {
        UInt32 next = dr::gather<UInt32>(next_state, state * n_symbols + symbol, active);
        return dr::select(active, next, state);
    }

    UInt32 accepts(const UInt32 &state, Mask active) const {
        return dr::gather<UInt32>(accept_mask, state, active);
    }

    /**
     * \brief Build the automaton from the queries' depth ranges.
     *
     * The depth is the number of \c S and \c V symbols pushed. Event
     * queries test the state after the event, segment queries the state
     * before the segment's end event: both accept
     * <tt>min_depth <= depth before the event < max_depth</tt>. Event
     * queries also reject tagged events.
     *
     * The state is (depth clamped at \c d_max, tagged), plus a start and a
     * trap state. Every predicate is constant beyond \c d_max.
     *
     * \param max_depth Integrator maximum depth, no state is reached beyond.
     */
    static PathDFA from_depths(const std::vector<PathQuery> &queries,
                               uint32_t n_tags, uint32_t max_depth) {
        if (queries.size() > 32)
            Throw("At most 32 path queries are supported, got %zu.", queries.size());

        uint32_t d_max = 1;
        for (const PathQuery &q : queries) {
            d_max = std::max(d_max, q.min_depth + 1);
            if (q.max_depth != (uint32_t) -1)
                d_max = std::max(d_max, q.max_depth + 1);
        }
        d_max = std::min(d_max, max_depth);

        const uint32_t start = 0, trap = 1, n_sym = (uint32_t) PathSymbol::FirstTag + n_tags;
        auto id = [](uint32_t d, uint32_t tagged) { return 2 + 2 * d + tagged; };
        uint32_t n_states = id(d_max, 1) + 1;

        std::vector<uint32_t> next(n_states * n_sym, trap), accept(n_states, 0);
        next[start * n_sym + +PathSymbol::L] = id(0, 0);

        for (uint32_t d = 0; d <= d_max; ++d) {
            for (uint32_t tagged = 0; tagged < 2; ++tagged) {
                uint32_t s = id(d, tagged), *row = next.data() + s * n_sym;
                row[+PathSymbol::S] = row[+PathSymbol::V] = id(std::min(d + 1, d_max), 0);
                std::fill(row + +PathSymbol::FirstTag, row + n_sym, id(d, 1));

                for (size_t i = 0; i < queries.size(); ++i) {
                    uint32_t lo = queries[i].min_depth, hi = queries[i].max_depth;
                    bool ok = queries[i].segment
                                  ? lo <= d && d < hi
                                  : !tagged && lo < d && d - 1 < hi;
                    accept[s] |= (uint32_t) ok << i;
                }
            }
        }

        PathDFA f;
        f.next_state  = dr::load<UInt32Storage>(next.data(), next.size());
        f.accept_mask = dr::load<UInt32Storage>(accept.data(), accept.size());
        f.start_state = start;
        f.n_symbols   = n_sym;
        return f;
    }
};

/**
 * \brief Tag symbol of each tagged object (BSDF, shape or phase function of
 * one domain), 0 for untagged objects.
 */
template <typename Float, typename Spectrum>
struct TagTable {
    MI_IMPORT_TYPES()

    /// Tag symbol per object, looked up in scalar variants.
    std::unordered_map<const Object *, uint32_t> entries;
    /// Tag symbol indexed by registry id, JIT variants only.
    DynamicBuffer<UInt32> by_id;

    TagTable() = default;

    TagTable(const std::vector<std::pair<const Object *, uint32_t>> &entries_)
        : entries(entries_.begin(), entries_.end()) {
        if constexpr (dr::is_jit_v<Float>) {
            uint32_t max_rid = 0;
            for (const auto &[obj, sym] : entries)
                max_rid = std::max(max_rid, jit_registry_id(obj));

            std::vector<uint32_t> table(max_rid + 1, 0);
            for (const auto &[obj, sym] : entries)
                table[jit_registry_id(obj)] = sym;

            by_id = dr::load<DynamicBuffer<UInt32>>(table.data(), table.size());
        }
    }

    template <typename Ptr> UInt32 lookup(const Ptr &ptr, Mask active) const {
        if (entries.empty())
            return 0;
            
        if constexpr (dr::is_jit_v<Float>) {
            UInt32 rid = dr::reinterpret_array<UInt32>(ptr);
            return dr::gather<UInt32>(by_id, rid, active && rid < (uint32_t) dr::width(by_id));
        } else {
            auto it = entries.find(static_cast<const Object *>(ptr));
            return active && it != entries.end() ? it->second : 0u;
        }
    }
};

NAMESPACE_END(mitsuba)

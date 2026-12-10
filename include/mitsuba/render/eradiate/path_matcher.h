#pragma once

#include <mitsuba/core/logger.h>
#include <mitsuba/core/object.h>
#include <mitsuba/render/fwd.h>
#include <mitsuba/render/eradiate/lpe.h>
#include <drjit/dynamic.h>
#include <string>
#include <vector>
#include <unordered_map>

NAMESPACE_BEGIN(mitsuba)

/**
 * \brief Deterministic finite automaton over \ref PathSymbol.
 *
 * One automaton matching a set of Light Path Expressions, compiled by the
 * constructor (\ref lpe_compile). Each lane carries its state, and updates it
 * by pushing the event symbol and object tag. Each state has an associated
 * accept mask, in which bit \c i is set when pattern \c i is matched.
 *
 * The scene's tags are bound to symbols through \ref bind, which must be
 * called before pushing events.
 */
template <typename Float, typename Spectrum>
struct PathMatcher {
    MI_IMPORT_TYPES()
    using UInt32Storage = DynamicBuffer<UInt32>;

    PathMatcher() = default;

    /**
     * \brief Compile LPE \c patterns into one automaton.
     *
     * \param patterns  Light Path Expressions, read from the camera to the
     *                  light. Order of the patterns correspond to the accept
     *                  mask bits.
     * \param reverse   Events are pushed from the emitter (light tracing).
     */
    PathMatcher(const std::vector<std::string> &patterns, bool reverse) {
        LPETables tables = lpe_compile(patterns, reverse);
        m_next          = load(tables.next_state);
        m_accept        = load(tables.accept_mask);
        m_start         = tables.start_state;
        m_n_symbols     = tables.n_symbols;
        m_tagged_events = std::move(tables.tagged_events);
    }

    /**
     * \brief Map a scene's tags to the automaton's symbols.
     *
     * \param tag_names  Scene tag names indexed by tag, \c "" for 0
     *                   (untagged), as \ref Scene::tag_names.
     *
     * Builds a mapping table from any of the possible events (with
     * <symbol, tag> counting as an event), to the symbols in the DFA table.
     * Throws if a pattern names a tag not in \c tag_names.
     *
     * \note Must be called before using the DFA.
     */
    void bind(const std::vector<std::string> &tag_names) {
        constexpr uint32_t n_bases = +PathSymbol::FirstTag;

        m_n_tags = (uint32_t) tag_names.size();

        // Create a mapping of tag names to tag indices.
        std::unordered_map<std::string_view, uint32_t> tag_to_idx;
        for (uint32_t tag = 1; tag < m_n_tags; ++tag)
            tag_to_idx.emplace(tag_names[tag], tag);

        // Initialize the table with the bare symbols.
        std::vector<uint32_t> symbols((size_t) n_bases * m_n_tags);
        for (uint32_t base = 0; base < n_bases; ++base)
            for (uint32_t tag = 0; tag < m_n_tags; ++tag)
                symbols[base * m_n_tags + tag] = base;

        for (const auto &[event, symbol] : m_tagged_events) {
            const auto &[base, name] = event;
            auto it = tag_to_idx.find(name);
            if (it == tag_to_idx.end())
                Throw("LPE tag \"%s\" is not declared in the scene's tags.", name);

            symbols[base * m_n_tags + it->second] = symbol;
        }
        m_symbols = load(symbols);
    }

    /// State before any symbol is read.
    UInt32 start() const { return m_start; }

    /**
     * \brief Push an event and advance the automaton.
     *
     * \param state     Current automaton state.
     * \param sym       Base symbol of the pushed event (\ref PathSymbol).
     * \param tag       Object's scene tag (0 if untagged).
     * \param active    Active flag.
     *
     * \return  The next state (\c state if active is false).
     */
    UInt32 push(const UInt32 &state, uint32_t sym, const UInt32 &tag,
                Mask active) const {
        UInt32 symbol = sym;

        if (!m_tagged_events.empty()) {
            // Retrieve the symbol associated with the (sym, tag) pair.
            UInt32 t = dr::select(tag < m_n_tags, tag, 0u);
            symbol = dr::gather<UInt32>(m_symbols, sym * m_n_tags + t, active);
        }

        UInt32 next = dr::gather<UInt32>(m_next, state * m_n_symbols + symbol, active);

        return dr::select(active, next, state);
    }

    /// Accept bitmask of \c state, bit \c i for pattern \c i.
    UInt32 accepts(const UInt32 &state, Mask active) const {
        return dr::gather<UInt32>(m_accept, state, active);
    }

    /// Pattern \c i's bit of \c accept_mask.
    static Mask pass(size_t i, const UInt32 &accept_mask) {
        return (accept_mask & (1u << i)) != 0;
    }

private:
    static UInt32Storage load(const std::vector<uint32_t> &v) {
        return dr::load<UInt32Storage>(v.data(), v.size());
    }

    /// Transitions table indexed by [state * m_n_symbols + symbol].
    UInt32Storage m_next;
    UInt32Storage m_accept;

    /// Symbol of each event indexed by [base * m_n_tags + scene tag].
    UInt32Storage m_symbols;

    uint32_t m_start = 0;
    uint32_t m_n_symbols = 0;

    /// Tagged event symbols, mapped to scene tags by bind.
    std::map<std::pair<uint32_t, std::string>, uint32_t> m_tagged_events;

    /// Number of scene tags, 0 (untagged) included.
    uint32_t m_n_tags = 1;
};

NAMESPACE_END(mitsuba)

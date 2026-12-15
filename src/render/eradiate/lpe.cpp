#include <mitsuba/core/logger.h>
#include <mitsuba/core/string.h>
#include <mitsuba/render/eradiate/lpe.h>
#include <algorithm>

NAMESPACE_BEGIN(mitsuba)

namespace {

using PS = PathSymbol;

constexpr uint32_t Eps = (uint32_t) -1;

/// Base symbol written \c c (C, L, S or V), \c Eps for any other character.
uint32_t base_symbol(char c) {
    switch (c) {
        case 'C': return +PS::C;
        case 'L': return +PS::L;
        case 'S': return +PS::S;
        case 'V': return +PS::V;
        default:  return Eps;
    }
}

/// Thompson NFA, edges are (symbol or Eps, target).
struct NFA {
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> edges;

    uint32_t add() {
        edges.emplace_back();
        return (uint32_t) edges.size() - 1;
    }
    void link(uint32_t a, uint32_t sym, uint32_t b) { edges[a].emplace_back(sym, b); }
};

struct Frag {
    uint32_t start, accept;
};

/// A tagged event: <S,name>, <V,name>, <S,^name> or <V,^name>.
struct Tag {
    uint32_t base;
    std::string name;
    bool exclude;
};

/// Position in a pattern, shared by the tag scan and the parser.
struct Reader {
    const std::string &s;
    size_t i = 0;

    [[noreturn]] void fail(const std::string &what) const {
        Throw("LPE \"%s\": %s at position %zu.", s, what, i);
    }

    char peek() const { return i < s.size() ? s[i] : '\0'; }

    void expect(char c) {
        if (peek() != c)
            fail(tfm::format("expected '%c'", c));
        ++i;
    }

    /// Read the tagged event starting at the current '<'.
    Tag read_tag() {
        ++i;
        uint32_t base = base_symbol(peek());
        if (base == Eps)
            fail("expected an event symbol after '<'");
        // Only surface and medium events carry tags so far.
        if (base != +PS::S && base != +PS::V)
            fail(tfm::format("tags on '%c' events are not supported", peek()));
        ++i;
        expect(',');
        bool exclude = peek() == '^';
        if (exclude)
            ++i;
        size_t end = s.find('>', i);
        if (end == std::string::npos)
            fail("expected '>'");
        std::string name = string::trim(std::string_view(s).substr(i, end - i));
        if (name.empty())
            fail("empty tag name");
        i = end + 1;
        return { base, name, exclude };
    }
};

/**
 * Recursive descent parser building the NFA directly. The states of a
 * fragment are contiguous and only linked to each other, so repetition
 * clones them instead of re-parsing.
 */
struct Parser : Reader {
    NFA &nfa;
    /// Tagged events, numbered beforehand by \ref lpe_compile.
    const LPETables &t;
    bool reverse;

    Parser(NFA &nfa, const std::string &s, const LPETables &t, bool reverse)
        : Reader{ s }, nfa(nfa), t(t), reverse(reverse) {}

    Frag parse() {
        if (s.empty())
            fail("empty pattern");
        Frag f = alternation();
        if (i != s.size())
            fail(tfm::format("unexpected '%c'", peek()));
        return f;
    }

    // ------------------------------------------------------------- fragments

    Frag set(const std::vector<uint32_t> &syms) {
        uint32_t a = nfa.add(), b = nfa.add();
        for (uint32_t sym : syms)
            nfa.link(a, sym, b);
        return { a, b };
    }

    Frag empty() {
        uint32_t a = nfa.add();
        return { a, a };
    }

    Frag cat(Frag x, Frag y) {
        nfa.link(x.accept, Eps, y.start);
        return { x.start, y.accept };
    }

    Frag alt(Frag x, Frag y) {
        uint32_t a = nfa.add(), b = nfa.add();
        nfa.link(a, Eps, x.start);
        nfa.link(a, Eps, y.start);
        nfa.link(x.accept, Eps, b);
        nfa.link(y.accept, Eps, b);
        return { a, b };
    }

    Frag opt(Frag x) {
        uint32_t a = nfa.add(), b = nfa.add();
        nfa.link(a, Eps, x.start);
        nfa.link(a, Eps, b);
        nfa.link(x.accept, Eps, b);
        return { a, b };
    }

    Frag star(Frag x) {
        nfa.link(x.accept, Eps, x.start);
        return opt(x);
    }

    /// Copy of the fragment \c f made of the states <tt>[first, end)</tt>.
    Frag clone(Frag f, uint32_t first, uint32_t end) {
        uint32_t off = (uint32_t) nfa.edges.size() - first;
        nfa.edges.resize(nfa.edges.size() + (end - first));
        for (uint32_t k = first; k < end; ++k)
            for (auto [sym, dst] : nfa.edges[k])
                nfa.edges[k + off].emplace_back(sym, dst + off);
        return { f.start + off, f.accept + off };
    }

    /// \c f repeated <tt>{lo,hi}</tt> times, \c hi = Eps if unbounded.
    Frag repeat(Frag f, uint32_t first, uint32_t lo, uint32_t hi) {
        // Clone before linking: a linked copy has an edge leaving the range.
        uint32_t end = (uint32_t) nfa.edges.size(), n = hi == Eps ? lo + 1 : hi;
        std::vector<Frag> copies{ f };
        while (copies.size() < n)
            copies.push_back(clone(f, first, end));
        Frag r = empty();
        for (uint32_t k = 0; k < n; ++k)
            r = cat(r, k < lo ? copies[k] : hi == Eps ? star(copies[k]) : opt(copies[k]));
        return r;
    }

    /// Symbols with base \c base, except the tagged event \c except.
    std::vector<uint32_t> base_events(uint32_t base, uint32_t except = Eps) const {
        std::vector<uint32_t> syms{ base };
        for (const auto &[event, sym] : t.tagged_events)
            if (event.first == base && sym != except)
                syms.push_back(sym);
        return syms;
    }

    // --------------------------------------------------------------- grammar

    Frag alternation() {
        Frag f = concatenation();
        while (peek() == '|') {
            ++i;
            f = alt(f, concatenation());
        }
        return f;
    }

    Frag concatenation() {
        Frag f = empty();
        while (peek() != '\0' && peek() != '|' && peek() != ')') {
            Frag p = repetition();
            f = reverse ? cat(p, f) : cat(f, p);
        }
        return f;
    }

    Frag repetition() {
        uint32_t first = (uint32_t) nfa.edges.size();
        Frag f = atom();
        while (true) {
            char c = peek();
            if (c == '*') {
                ++i;
                f = star(f);
            } else if (c == '+') {
                ++i;
                f = repeat(f, first, 1, Eps);
            } else if (c == '?') {
                ++i;
                f = opt(f);
            } else if (c == '{') {
                ++i;
                uint32_t lo = number(), hi = lo;
                if (peek() == ',') {
                    ++i;
                    hi = peek() == '}' ? Eps : number();
                }
                expect('}');
                if (hi != Eps && hi < lo)
                    fail(tfm::format("invalid repetition {%u,%u}", lo, hi));
                if ((hi == Eps ? lo : hi) > LPE_MAX_REPEAT)
                    fail(tfm::format("repetition count exceeds %u", LPE_MAX_REPEAT));
                f = repeat(f, first, lo, hi);
            } else {
                return f;
            }
        }
    }

    uint32_t number() {
        size_t start = i;
        uint32_t n = 0;
        while (peek() >= '0' && peek() <= '9')
            n = std::min(n * 10 + (uint32_t) (s[i++] - '0'), 1000000u);
        if (i == start)
            fail("expected a number");
        return n;
    }

    Frag atom() {
        switch (peek()) {
            case '(': {
                ++i;
                Frag f = alternation();
                expect(')');
                return f;
            }
            case '[': return set(event_class());
            default: return set(event());
        }
    }

    /// Symbols matched by a single event: C, L, S, V, ., <S,tag>, <S,^tag>, ...
    std::vector<uint32_t> event() {
        if (peek() == '<') {
            Tag tag = read_tag();
            uint32_t sym = t.tagged_events.at({ tag.base, tag.name });
            return tag.exclude ? base_events(tag.base, sym)
                               : std::vector<uint32_t>{ sym };
        }
        if (peek() == '.') {  // any event: every symbol
            ++i;
            std::vector<uint32_t> all(t.n_symbols);
            for (uint32_t sym = 0; sym < t.n_symbols; ++sym)
                all[sym] = sym;
            return all;
        }
        uint32_t base = base_symbol(peek());
        if (base == Eps)
            fail(peek() ? tfm::format("unexpected '%c'", peek())
                        : std::string("unexpected end"));
        ++i;
        return base_events(base);
    }

    /// [ab...]: union of the listed events, [^ab...]: its complement.
    std::vector<uint32_t> event_class() {
        ++i;
        bool negate = peek() == '^';
        if (negate)
            ++i;
        std::vector<bool> listed(t.n_symbols, false);
        do {
            for (uint32_t sym : event())
                listed[sym] = true;
        } while (peek() != ']' && peek() != '\0');
        expect(']');

        std::vector<uint32_t> syms;
        for (uint32_t sym = 0; sym < t.n_symbols; ++sym)
            if (listed[sym] != negate)
                syms.push_back(sym);
        if (syms.empty())
            fail("event class matches nothing");
        return syms;
    }
};

/// Reachable-only subset construction, false past LPE_MAX_STATES.
bool determinize(const NFA &nfa, const std::vector<uint32_t> &starts,
                 const std::vector<uint32_t> &accept_bits, LPETables &t) {
    std::map<std::vector<uint32_t>, uint32_t> ids;
    std::vector<const std::vector<uint32_t> *> sets;
    std::vector<uint32_t> mark(nfa.edges.size(), 0);
    uint32_t stamp = 0;

    // all NFA states reachable through Eps edges from the `from` start states
    // (including `from). Each distinct closure corresponds to one DFA state.
    auto closure = [&](const std::vector<uint32_t> &from) {
        std::vector<uint32_t> out;
        ++stamp;
        for (uint32_t s : from)
            if (mark[s] != stamp) {
                mark[s] = stamp;
                out.push_back(s);
            }
        for (size_t k = 0; k < out.size(); ++k)
            for (auto [sym, dst] : nfa.edges[out[k]])
                if (sym == Eps && mark[dst] != stamp) {
                    mark[dst] = stamp;
                    out.push_back(dst);
                }
        std::sort(out.begin(), out.end());
        return out;
    };

    // Adds a set (DFA state) to `ids`. If it is seen for the first time, add
    // to the `sets` to process, and compute the corresponding accept mask (OR).
    auto id_of = [&](std::vector<uint32_t> set) {
        auto [it, inserted] = ids.try_emplace(std::move(set), (uint32_t) sets.size());
        if (inserted) {
            sets.push_back(&it->first);
            uint32_t mask = 0;
            for (uint32_t s : it->first)
                mask |= accept_bits[s];
            t.accept_mask.push_back(mask);
        }
        return it->second;
    };

    t.next_state.clear();
    t.accept_mask.clear();
    t.start_state = id_of(closure(starts));

    std::vector<std::vector<uint32_t>> moves(t.n_symbols);

    // Process sets corresponding to DFA states (set of NFA states)
    for (size_t d = 0; d < sets.size(); ++d) {
        if (sets.size() > LPE_MAX_STATES)
            return false;
        for (auto &m : moves)
            m.clear();

        // Get the destination states reachable through non EPS symbols.
        for (uint32_t s : *sets[d])
            for (auto [sym, dst] : nfa.edges[s])
                if (sym != Eps)
                    moves[sym].push_back(dst);

        // Get the DFA set id of the closure of the target state. An empty set
        // corresponds to a trap state. `id_of` expands `sets`.
        for (const auto &m : moves)
            t.next_state.push_back(id_of(closure(m)));
    }
    return sets.size() <= LPE_MAX_STATES;
}

/// Hopcroft minimization of a complete DFA.
void minimize(LPETables &t) {
    // `n` number of states, `k` number of symbols
    const uint32_t n = (uint32_t) t.accept_mask.size();
    const uint32_t k = t.n_symbols;

    // Create a backward map of each (state, symbol). For all pairs (u,c):
    // `inv` is a flat buffer that stores all the states that go to u on symbol c
    // `off` gives the offset in `inv` for the pairs, first filled by doing a
    std::vector<uint32_t> off(k * n + 1, 0);
    std::vector<uint32_t> inv(n * k);

    // Forward pass on all source state s reaching u with c, accumulating the count.
    for (uint32_t s = 0; s < n; ++s)
        for (uint32_t c = 0; c < k; ++c)
            off[c * n + t.next_state[s * k + c] + 1]++;

    // Turn count buffer into a cumulative sum to become an offset for `inv`.
    for (size_t j = 1; j < off.size(); ++j)
        off[j] += off[j - 1];

    {
        // Fill `inv` with source state s that reach u through c in bucket (c,u).
        std::vector<uint32_t> pos(off.begin(), off.end() - 1);
        for (uint32_t s = 0; s < n; ++s)
            for (uint32_t c = 0; c < k; ++c)
                inv[pos[c * n + t.next_state[s * k + c]]++] = s;
    }

    // Initial partition: one block per accept mask.
    std::vector<uint32_t> block(n);
    std::vector<std::vector<uint32_t>> blocks;
    std::map<uint32_t, uint32_t> by_mask;
    for (uint32_t s = 0; s < n; ++s) {
        auto [it, inserted] = by_mask.try_emplace(t.accept_mask[s], (uint32_t) blocks.size());
        if (inserted)
            blocks.emplace_back();
        blocks[it->second].push_back(s);
        block[s] = it->second;
    }

    // `work` queue of splitter blocks, `in_work[b]` true if block b is queued.
    std::vector<uint32_t> work, count(blocks.size(), 0), touched, marked_list;
    std::vector<bool> in_work(blocks.size(), true), marked(n, false);
    for (uint32_t b = 0; b < blocks.size(); ++b)
        work.push_back(b);

    // Refine until no block can be split
    while (!work.empty()) {
        uint32_t a = work.back();
        work.pop_back();
        in_work[a] = false;
        std::vector<uint32_t> splitter = blocks[a]; // get a copy

        for (uint32_t c = 0; c < k; ++c) {
            // Mark every state that goes into the splitter on `c`, count the
            // marked states per block and list the blocks that have any.
            for (uint32_t u : splitter)
                for (uint32_t j = off[c * n + u]; j < off[c * n + u + 1]; ++j) {
                    uint32_t s = inv[j];
                    if (marked[s])
                        continue;
                    marked[s] = true;
                    marked_list.push_back(s);
                    if (count[block[s]]++ == 0)
                        touched.push_back(block[s]);
                }

            for (uint32_t b : touched) {
                // Split block b if only part part of the block go into the splitter.
                // Marked states move to a new block `z`, the others stay in `b`.
                if (count[b] < blocks[b].size()) {
                    uint32_t z = (uint32_t) blocks.size();
                    std::vector<uint32_t> keep, moved;
                    for (uint32_t s : blocks[b])
                        (marked[s] ? moved : keep).push_back(s);
                    for (uint32_t s : moved)
                        block[s] = z;
                    blocks[b] = std::move(keep);
                    blocks.push_back(std::move(moved));
                    count.push_back(0);
                    in_work.push_back(false);
                    // If `b` is still queued, queue `z` as well. Otherwise
                    // the old `b` was already used as a splitter, and queuing
                    // the smaller half is enough: it gives the same splits as
                    // the other half. This keeps the cost to O(k n log n).
                    uint32_t add = in_work[b] || blocks[z].size() <= blocks[b].size() ? z : b;
                    in_work[add] = true;
                    work.push_back(add);
                }
                count[b] = 0;
            }
            // Reset the scratch arrays for the next symbol.
            touched.clear();
            for (uint32_t s : marked_list)
                marked[s] = false;
            marked_list.clear();
        }
    }

    const uint32_t m = (uint32_t) blocks.size();
    std::vector<uint32_t> next(m * k), accept(m);
    for (uint32_t b = 0; b < m; ++b) {
        uint32_t rep = blocks[b][0];
        accept[b] = t.accept_mask[rep];
        for (uint32_t c = 0; c < k; ++c)
            next[b * k + c] = block[t.next_state[rep * k + c]];
    }
    t.next_state = std::move(next);
    t.accept_mask = std::move(accept);
    t.start_state = block[t.start_state];
}

/// Number the tagged events in \c t, add the patterns to \c nfa.
std::vector<Frag> parse(const std::vector<std::string> &patterns, bool reverse,
                        LPETables &t, NFA &nfa) {
    // Number the tagged events first, in order of appearance: S, V and .
    // need them all. In a valid pattern, '<' only starts a tagged event.
    for (const std::string &p : patterns) {
        Reader r{ p };
        while ((r.i = p.find('<', r.i)) != std::string::npos) {
            Tag tag = r.read_tag();
            uint32_t next = +PS::FirstTag + (uint32_t) t.tagged_events.size();
            t.tagged_events.try_emplace({ tag.base, tag.name }, next);
        }
    }
    t.n_symbols = +PS::FirstTag + (uint32_t) t.tagged_events.size();

    std::vector<Frag> frags;
    for (const std::string &p : patterns)
        frags.push_back(Parser(nfa, p, t, reverse).parse());
    return frags;
}

} // namespace

void lpe_check(const std::string &pattern) {
    LPETables t;
    NFA nfa;
    parse({ pattern }, /* reverse = */ false, t, nfa);
}

LPETables lpe_compile(const std::vector<std::string> &patterns, bool reverse) {
    if (patterns.size() > 32)
        Throw("At most 32 LPE patterns are supported, got %zu.", patterns.size());

    LPETables t;
    NFA nfa;
    std::vector<Frag> frags = parse(patterns, reverse, t, nfa);

    std::vector<uint32_t> starts, accept_bits(nfa.edges.size(), 0);
    for (size_t i = 0; i < frags.size(); ++i) {
        starts.push_back(frags[i].start);
        accept_bits[frags[i].accept] |= 1u << i;
    }

    if (!determinize(nfa, starts, accept_bits, t)) {
        std::string counts;
        for (size_t i = 0; i < patterns.size(); ++i) {
            LPETables alone;
            alone.n_symbols = t.n_symbols;
            bool ok = determinize(nfa, { starts[i] }, accept_bits, alone);
            counts += tfm::format("%s\"%s\": %s", i ? "; " : "", patterns[i],
                ok ? std::to_string(alone.accept_mask.size())
                   : ">" + std::to_string(LPE_MAX_STATES));
        }
        Throw("LPE automaton exceeds %u states. States per pattern alone: %s.",
              LPE_MAX_STATES, counts);
    }

    minimize(t);
    return t;
}

NAMESPACE_END(mitsuba)

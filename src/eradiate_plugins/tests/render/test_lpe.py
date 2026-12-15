import itertools

import mitsuba as mi
import pytest


def run(t, events):
    """Accept mask after reading ``events``: a string of C L S V, or a list
    also holding tagged events such as ``"<S,a>"``. A tagged event no pattern
    names reads as its base symbol, as in ``PathMatcher.bind``."""
    base = {"C": 0, "L": 1, "S": 2, "V": 3}
    tagged = {
        f"<{'CLSV'[b]},{name}>": sym for (b, name), sym in t.tagged_events.items()
    }
    state = t.start_state
    for e in events:
        symbol = tagged.get(e, base[e[1] if e.startswith("<") else e])
        state = t.next_state[state * t.n_symbols + symbol]
    return t.accept_mask[state]


def test_literal_and_concat():
    t = mi.lpe_compile(["CL"])
    assert run(t, "CL") == 0b1
    assert run(t, "CSL") == 0
    assert run(t, "C") == 0


def test_wildcard_star():
    t = mi.lpe_compile(["C.*L"])
    assert run(t, "CL") == 0b1
    assert run(t, "CSL") == 0b1
    assert run(t, "CSVSL") == 0b1
    assert run(t, "CS") == 0


def test_plus_and_alternation_multi_pattern():
    t = mi.lpe_compile(["CS+L", "C(S|V)*L"])
    assert run(t, "CSL") == 0b11
    assert run(t, "CL") == 0b10
    assert run(t, "CVSVL") == 0b10
    assert run(t, "CSVSL") == 0b10


def test_bounded_repetition():
    t = mi.lpe_compile(["CS{2,3}L"])
    assert run(t, "CSL") == 0
    assert run(t, "CSSL") == 0b1
    assert run(t, "CSSSL") == 0b1
    assert run(t, "CSSSSL") == 0


def test_exact_repetition():
    t = mi.lpe_compile(["CS{2}L"])
    assert run(t, "CSL") == 0
    assert run(t, "CSSL") == 0b1
    assert run(t, "CSSSL") == 0


def test_open_ended_repetition():
    t = mi.lpe_compile(["CS{2,}L"])
    assert run(t, "CSL") == 0
    assert run(t, "CSSL") == 0b1
    assert run(t, "CSSSSSL") == 0b1


def test_trap_state_is_sticky():
    t = mi.lpe_compile(["CL"])
    assert run(t, "CS") == 0
    assert run(t, "CSL") == 0
    assert run(t, "CSLL") == 0


@pytest.mark.parametrize(
    "pattern",
    [
        "CX L",
        "C(SL",
        "",
        "CS{0,100}L",
        "CS{3,1}L",
        "CS{33}L",
        "CS{33,}L",
        "C<L",
        "C<S,>L",
        "C<S,a L",
        "C<a>L",
        "C<X,a>L",
        "C)",
        "C[]L",
        "C[^]L",
        "C[SL",
        "C[",
        "CS]L",
        "C[S|V]L",
        "C[S^V]L",
        "C[(S)]L",
        "C[^.]L",
        "C[^CLSV]L",
    ],
)
def test_invalid_patterns_raise(pattern):
    with pytest.raises(RuntimeError, match="LPE"):
        mi.lpe_compile([pattern])


def test_no_tags():
    t = mi.lpe_compile(["CL"])
    assert t.n_symbols == 4
    assert t.tagged_events == {}


def test_too_many_patterns():
    mi.lpe_compile(["S"] * 32)
    with pytest.raises(RuntimeError, match="At most 32"):
        mi.lpe_compile(["S"] * 33)


def test_group():
    t = mi.lpe_compile(["C.*<S,walls>.*L"])
    assert t.n_symbols == 5
    assert t.tagged_events == {(2, "walls"): 4}
    assert run(t, ["C", "S", "<S,walls>", "S", "L"]) == 0b1
    assert run(t, "CSSL") == 0


def test_tagged_event_numbering():
    # Numbered in order of first appearance, per base symbol, tag names
    # unchecked until bound to a scene.
    t = mi.lpe_compile(["C<S,b>L", "C<V,a>L", "C<S,a>L", "C<S,b>SL"])
    assert t.tagged_events == {(2, "b"): 4, (3, "a"): 5, (2, "a"): 6}
    assert t.n_symbols == 7
    # Spaces around the name are ignored.
    t = mi.lpe_compile(["C<S, b >L"])
    assert t.tagged_events == {(2, "b"): 4}


def test_tagged_events():
    t = mi.lpe_compile(["CSL", "C<S,a>L", "C<S,b>L", "C.L"])
    assert run(t, "CSL") == 0b1001
    assert run(t, ["C", "<S,a>", "L"]) == 0b1011
    assert run(t, ["C", "<S,b>", "L"]) == 0b1101
    # Tags no pattern names (for that base symbol): bare events.
    assert run(t, ["C", "<S,c>", "L"]) == 0b1001
    assert run(t, ["C", "<V,a>", "L"]) == 0b1000


def test_bare_events_and_wildcard_with_tags():
    t = mi.lpe_compile(["CVL", "C.L", "C<S,a>*L"])
    assert run(t, ["C", "<V,a>", "L"]) == 0b011
    assert run(t, ["C", "<S,a>", "L"]) == 0b110
    assert run(t, "CSSL") == 0
    assert run(t, "CL") == 0b100


def test_exclusion():
    t = mi.lpe_compile(["C<S,^a>L", "C<S,b>L", "C<V,^a>L"])
    assert run(t, "CSL") == 0b001
    assert run(t, ["C", "<S,a>", "L"]) == 0
    assert run(t, ["C", "<S,b>", "L"]) == 0b011
    assert run(t, "CVL") == 0b100
    assert run(t, ["C", "<V,a>", "L"]) == 0


EVENTS = ["C", "L", "S", "<S,a>", "<S,b>", "<S,c>", "V", "<V,a>"]


@pytest.mark.parametrize(
    "pattern, expected",
    [
        ("[<S,a><S,b>]", {"<S,a>", "<S,b>"}),
        ("[S<S,a>]", {"S", "<S,a>", "<S,b>", "<S,c>"}),
        ("[<S,a>VL]", {"<S,a>", "V", "<V,a>", "L"}),
        ("[<S,^a><S,b>]", {"S", "<S,b>", "<S,c>"}),
        # Union of exclusions: excludes nothing.
        ("[<S,^a><S,^b>]", {"S", "<S,a>", "<S,b>", "<S,c>"}),
        ("[.]", set(EVENTS)),
        # The complement is over every event, not only surfaces.
        ("[^<S,a><S,b>]", {"C", "L", "S", "<S,c>", "V", "<V,a>"}),
        ("[^<S,a><S,b>VLC]", {"S", "<S,c>"}),
        ("[^<S,^a>]", {"C", "L", "<S,a>", "V", "<V,a>"}),
    ],
)
def test_event_class(pattern, expected):
    # The second pattern makes every tagged event a symbol of its own.
    t = mi.lpe_compile([pattern, "<S,a><S,b><S,c><V,a>"])
    assert {e for e in EVENTS if run(t, [e]) & 0b1} == expected
    # Exactly one event.
    assert run(t, []) == 0
    assert run(t, ["<S,a>", "<S,a>"]) == 0


def test_event_class_repetition():
    t = mi.lpe_compile(["C[<S,a><S,b>]{2,3}L", "C(<S,a>|<S,b>){2,3}L"])
    assert run(t, ["C", "<S,a>", "L"]) == 0
    assert run(t, ["C", "<S,a>", "<S,b>", "L"]) == 0b11
    assert run(t, ["C", "<S,b>", "<S,b>", "<S,a>", "L"]) == 0b11
    assert run(t, ["C", "<S,a>", "S", "L"]) == 0


def test_reverse():
    """The reversed tables accept exactly the event-reversed paths."""
    patterns = [
        "C<S,a>VL",
        "C.*<V,a>S{1,2}L",
        "CS+(V|<S,^a>)L",
        "C<S,b>*.L",
        "C<V,^b>L",
        "C[^<S,a>V]+[<V,a>L]",
    ]
    fwd = mi.lpe_compile(patterns)
    rev = mi.lpe_compile(patterns, reverse=True)
    assert fwd.tagged_events == rev.tagged_events
    assert sorted(fwd.tagged_events) == [(2, "a"), (2, "b"), (3, "a"), (3, "b")]

    events = ["C", "L", "S", "<S,a>", "<S,b>", "V", "<V,a>", "<V,b>"]
    seen = 0
    for n in range(5):
        for path in itertools.product(events, repeat=n):
            mask = run(fwd, path)
            assert run(rev, path[::-1]) == mask
            seen |= mask
    assert seen == 0b111111


def test_state_cap():
    # Light tracer: counting back from the recorded event is exponential...
    with pytest.raises(
        RuntimeError,
        match=r"exceeds 65536 states\. States per "
        r'pattern alone: "<S,a>\.\*L": \d+; "\.\{20\}S\.\*L": >65536\.',
    ):
        mi.lpe_compile(["<S,a>.*L", ".{20}S.*L"], reverse=True)
    # ... but not in the forward direction.
    assert len(mi.lpe_compile([".{20}S.*L"]).accept_mask) < 30


def test_minimal():
    assert len(mi.lpe_compile(["C(S|V)*L"]).accept_mask) == 4
    assert len(mi.lpe_compile(["C(C|L|S|V)*L"]).accept_mask) == 4
    assert len(mi.lpe_compile(["CS{2,3}L"]).accept_mask) == 7
    # A duplicated pattern adds no state.
    assert len(mi.lpe_compile(["C.*L", "C.*L"]).accept_mask) == 4

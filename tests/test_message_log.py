"""Tests for ``codehack_baselines.utils.message_log.compress_message_text``.

These tests cover the per-step ``text_message`` compressor that prevents a
single pathological NetHack turn (e.g. floating-eye paralysis with an adjacent
orc shaman casting on every game tick) from blowing past the model's context
window when ``<message_log>`` is built in ``codehack_baselines.agents.codehack``.
"""

import pytest

from codehack_baselines.utils.message_log import (
    MESSAGE_LOG_MAX_CHARS_PER_ENTRY,
    TRUNCATION_MARKER,
    compress_message_text,
)

# --- baseline / pass-through -------------------------------------------------


@pytest.mark.parametrize("text", ["", None])
def test_empty_input_returns_unchanged(text):
    assert compress_message_text(text) == text


def test_single_line_passes_through():
    assert compress_message_text("You hit the goblin.") == "You hit the goblin."


def test_short_unique_lines_pass_through_unchanged():
    text = "You descend the stairs.\no - a puce potion.\nThe door opens."
    assert compress_message_text(text) == text


def test_typical_normal_step_unchanged():
    """Reproduces step 213 from the failing run: 60 chars, no repeats."""
    text = "\nYou descend the stairs.\n" "o - a puce potion.\n" "The door opens.\n"
    assert compress_message_text(text) == text


# --- consecutive-line collapsing --------------------------------------------


def test_collapses_run_of_identical_lines():
    text = "\n".join(["The orc shaman points at you, then curses."] * 5)
    assert compress_message_text(text) == "The orc shaman points at you, then curses. (x5)"


def test_only_consecutive_repeats_are_collapsed():
    text = "a\na\nb\na\na\na"
    assert compress_message_text(text) == "a (x2)\nb\na (x3)"


def test_non_repeating_lines_are_left_alone():
    text = "alpha\nbeta\ngamma"
    assert compress_message_text(text) == "alpha\nbeta\ngamma"


def test_run_of_length_one_is_not_annotated():
    """Single occurrence must not gain a ``(x1)`` suffix."""
    out = compress_message_text("alone")
    assert "(x" not in out
    assert out == "alone"


def test_blank_lines_are_treated_like_any_other_line():
    """Two blank lines in a row collapse to ``"" (x2)`` — verifies the
    collapser does not special-case empty strings."""
    assert compress_message_text("\n\n") == " (x3)"  # split('\n') yields ['', '', '']


# --- size cap / truncation ---------------------------------------------------


def test_size_cap_enforced_with_marker():
    text = "x" * (MESSAGE_LOG_MAX_CHARS_PER_ENTRY * 2)
    out = compress_message_text(text)
    assert out.startswith(TRUNCATION_MARKER + "\n")
    # body length is exactly the cap
    body = out[len(TRUNCATION_MARKER) + 1 :]
    assert len(body) == MESSAGE_LOG_MAX_CHARS_PER_ENTRY


def test_size_cap_keeps_tail_not_head():
    """The tail must survive — that's where the agent's most recent in-game
    state lives (``"You can move again."``). Uses *distinct* filler lines so
    the dedupe step cannot collapse them, forcing the size cap to trigger."""
    filler = "\n".join(f"line_{i}_____padding________padding________" for i in range(200))
    assert len(filler) > MESSAGE_LOG_MAX_CHARS_PER_ENTRY  # precondition
    text = filler + "\nYou can move again."
    out = compress_message_text(text)
    assert out.endswith("You can move again.")
    assert out.startswith(TRUNCATION_MARKER)


def test_size_cap_disabled_when_max_chars_is_none():
    text = ("abc\n" * 5000).rstrip("\n")  # 5000 identical lines, no trailing empty
    out = compress_message_text(text, max_chars=None)
    assert TRUNCATION_MARKER not in out
    # de-dup still ran: 5000 identical lines -> single "abc (x5000)" line
    assert out == "abc (x5000)"


def test_under_cap_is_not_truncated():
    text = "x" * (MESSAGE_LOG_MAX_CHARS_PER_ENTRY - 1)
    out = compress_message_text(text)
    assert out == text
    assert TRUNCATION_MARKER not in out


def test_custom_max_chars_respected():
    text = "abcdefghij" * 50  # 500 chars, no consecutive repeats inside one line
    out = compress_message_text(text, max_chars=100)
    assert out.startswith(TRUNCATION_MARKER + "\n")
    body = out[len(TRUNCATION_MARKER) + 1 :]
    assert len(body) == 100
    # tail is preserved
    assert text.endswith(body)


# --- regression: the actual failing log -------------------------------------


def test_floating_eye_paralysis_log_compresses_below_cap():
    """Synthesizes the step-216 message_log shape from the crashed run.

    In production this entry was 5829 chars and step 217 was 11515 chars,
    causing the prompt to exceed the 8192-token context window. After
    compression each entry must be <= MESSAGE_LOG_MAX_CHARS_PER_ENTRY.
    """
    # Mimic the real bloat: a few unique lines plus ~100 identical filler lines.
    raw = "\n".join(
        [
            "You hit the floating eye!  You are frozen by the floating eye's gaze!",
            "The orc shaman casts a spell!",
            "The orc shaman is suddenly moving faster.",
        ]
        + ["The orc shaman points at you, then curses."] * 100
        + [
            "The orc shaman casts a spell at you!  You reel...",
        ]
        + ["The orc shaman points at you, then curses."] * 80
        + ["You can move again."]
    )

    assert len(raw) > MESSAGE_LOG_MAX_CHARS_PER_ENTRY  # precondition

    out = compress_message_text(raw)

    assert len(out) <= MESSAGE_LOG_MAX_CHARS_PER_ENTRY + len(TRUNCATION_MARKER) + 1
    # The "I can act again" tail must survive — the agent needs it.
    assert out.endswith("You can move again.")
    # Repeated curses got folded.
    assert "(x100)" in out or "(x80)" in out


def test_no_collapse_across_non_adjacent_duplicates():
    """``"a\\nb\\na"`` must remain ``"a\\nb\\na"`` — only *adjacent* runs
    collapse. Game messages where the same line reappears after intervening
    text must remain visible at both positions."""
    assert compress_message_text("a\nb\na") == "a\nb\na"

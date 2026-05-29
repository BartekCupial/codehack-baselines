"""Helpers for compressing per-step game messages before they enter the prompt.

A single primitive action in CodeHack can produce a very long ``text_message`` when
the agent is paralyzed (e.g. floating-eye gaze) and the surrounding game keeps
generating output: ``AutoMore`` will auto-press through every ``--More--``
prompt, concatenating dozens of repeated lines into one entry. Including such
entries verbatim in ``<message_log>`` can push the prompt past the model's
context window. ``compress_message_text`` keeps the message human-readable
while bounding its size.
"""

from typing import List, Optional

# Hard cap applied to each per-step ``text_message`` after de-duplication.
# Empirically (~60K samples from a full CodeHack run): median ~25 chars, p99 ~145,
# p99.9 ~327, with only a handful of outliers above 500 across all of normal
# play. 500 sits comfortably above the entire normal-play distribution (clips
# < 0.05 % of samples) while bounding worst-case ``<message_log>`` content to
# ~4.5 KB across both recent user messages (~1.5 K tokens) — well inside an
# 8 K-token context window. Pathological single-step bloats (floating-eye
# paralysis next to a persistent caster, ~6 KB raw) compress to the cap with
# the critical ``"You can move again."`` tail preserved by the tail-keep
# behaviour in :func:`compress_message_text`.
MESSAGE_LOG_MAX_CHARS_PER_ENTRY = 500

TRUNCATION_MARKER = "[...older messages truncated...]"


def compress_message_text(
    text: str,
    max_chars: Optional[int] = MESSAGE_LOG_MAX_CHARS_PER_ENTRY,
) -> str:
    """Collapse consecutive identical lines and cap the total length.

    - Runs of identical adjacent lines become ``"<line> (xN)"`` once ``N > 1``.
    - If the result still exceeds ``max_chars``, the most recent (tail)
      portion is kept and a ``TRUNCATION_MARKER`` line is prepended.
    - ``max_chars=None`` disables the size cap (de-duplication still runs).
    """
    if not text:
        return text

    collapsed: List[str] = []
    run_line: Optional[str] = None
    run_count = 0

    def _flush() -> None:
        if run_line is None:
            return
        if run_count > 1:
            collapsed.append(f"{run_line} (x{run_count})")
        else:
            collapsed.append(run_line)

    for line in text.split("\n"):
        if line == run_line:
            run_count += 1
        else:
            _flush()
            run_line = line
            run_count = 1
    _flush()

    compressed = "\n".join(collapsed)
    if max_chars is not None and len(compressed) > max_chars:
        compressed = TRUNCATION_MARKER + "\n" + compressed[-max_chars:]
    return compressed

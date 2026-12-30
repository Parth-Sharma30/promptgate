"""Deterministic token estimator and code-aware prompt trimmer."""

from __future__ import annotations

import re

from promptgate.models import ChatMessage, TrimmerConfig, TrimResult

_INLINE_SPACES_RE = re.compile(r"[ \t]+")


def estimate_tokens(text: str) -> int:
    """Estimate token count using a fast ~4 chars/token heuristic (min 1 for non-empty text)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _collapse_whitespace_preserve_code(text: str) -> str:
    """Collapse redundant spaces and blank lines without altering fenced ``` code blocks."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    output: list[str] = []
    in_fence = False
    blank_run = 0

    for line in lines:
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            blank_run = 0
            output.append(line.rstrip())
            continue

        if in_fence:
            output.append(line)
            blank_run = 0
            continue

        collapsed = _INLINE_SPACES_RE.sub(" ", line).strip()
        if not collapsed:
            blank_run += 1
            if blank_run <= 1:
                output.append("")
        else:
            blank_run = 0
            output.append(collapsed)

    while output and output[0] == "":
        output.pop(0)
    while output and output[-1] == "":
        output.pop()

    return "\n".join(output)


def trim_messages(messages: list[ChatMessage], cfg: TrimmerConfig) -> TrimResult:
    """Normalize whitespace, drop empty turns, and cap history while preserving leading system."""
    original_tokens = sum(estimate_tokens(msg.content) for msg in messages)

    if not cfg.enabled:
        return TrimResult(
            messages=list(messages),
            original_tokens=original_tokens,
            trimmed_tokens=original_tokens,
            tokens_saved=0,
            dropped_messages=0,
        )

    processed: list[ChatMessage] = []
    dropped = 0

    for msg in messages:
        if cfg.drop_empty_messages and not msg.content.strip():
            dropped += 1
            continue

        content = (
            _collapse_whitespace_preserve_code(msg.content)
            if cfg.collapse_whitespace
            else msg.content
        )

        if cfg.drop_empty_messages and not content.strip():
            dropped += 1
            continue

        processed.append(ChatMessage(role=msg.role, content=content))

    system_prefix: list[ChatMessage] = []
    idx = 0
    while idx < len(processed) and processed[idx].role.lower() == "system":
        system_prefix.append(processed[idx])
        idx += 1
    conversation = processed[idx:]

    remaining_budget = max(0, cfg.max_history_messages - len(system_prefix))
    if len(conversation) > remaining_budget:
        dropped += len(conversation) - remaining_budget
        conversation = conversation[-remaining_budget:] if remaining_budget > 0 else []

    final_messages = system_prefix + conversation
    trimmed_tokens = sum(estimate_tokens(msg.content) for msg in final_messages)
    tokens_saved = max(0, original_tokens - trimmed_tokens)

    return TrimResult(
        messages=final_messages,
        original_tokens=original_tokens,
        trimmed_tokens=trimmed_tokens,
        tokens_saved=tokens_saved,
        dropped_messages=dropped,
    )

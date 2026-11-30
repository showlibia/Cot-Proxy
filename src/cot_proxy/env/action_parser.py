"""Extract Python actions from assistant turns."""

import ast
import re
from dataclasses import dataclass
from textwrap import dedent

_FENCE_PATTERN = (
    r"(?<!`)(?P<fence>`{3,})(?!`)[ \t]*(?P<language>[\w+.-]*)[ \t]*(?:\n|\Z)"
    r"(?P<code>.*?)(?:^[ \t]*(?P=fence)`*(?!`)(?=[ \t\n]|\Z)|\Z)"
)
_FENCE_FLAGS = re.MULTILINE | re.DOTALL | re.IGNORECASE
_FENCED_BLOCK = re.compile(_FENCE_PATTERN, _FENCE_FLAGS)
_FENCE_OR_REASONING = re.compile(
    r"<(?P<tag>think|summary)>.*?</(?P=tag)>|" + _FENCE_PATTERN, _FENCE_FLAGS
)
_SUMMARY_TAG = re.compile(r"</?summary>", re.IGNORECASE)
_ACTION_FENCE_LANGUAGES = {"", "python", "py"}


@dataclass(frozen=True)
class ParsedAction:
    code: str
    had_chatter: bool
    chatter_chars: int
    fenced: bool
    raw_text: str


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _looks_like_python(code: str) -> bool:
    try:
        statements = ast.parse(code).body
    except SyntaxError:
        return False
    return any(
        not isinstance(statement, ast.Expr) or isinstance(statement.value, ast.Call)
        for statement in statements
    )


def extract_python_action(text: str, strip_think_blocks: bool = True) -> ParsedAction:
    """Prefer the first nonempty Python fence, then the first nonempty bare fence.

    Empty eligible fences are used only when there is no nonempty match. An
    unclosed fence extends to the end of the response. Chatter counts exclude
    stripped reasoning and edge whitespace on each side of the chosen fence.
    Extra visible fences count as chatter. For unfenced output, the fallback
    accepts syntax-valid text containing a Python statement or function call.
    """
    normalized = _normalize_newlines(text)
    visible = normalized
    if strip_think_blocks:
        # A reasoning block can contain fences, and fenced code can contain tag literals.
        visible = _FENCE_OR_REASONING.sub(
            lambda match: "" if match["tag"] else match[0], visible
        )

    blocks = list(_FENCED_BLOCK.finditer(visible))
    selected = min(
        (
            block
            for block in blocks
            if block["language"].lower() in _ACTION_FENCE_LANGUAGES
        ),
        key=lambda block: (not block["code"].strip(), not block["language"]),
        default=None,
    )
    if selected is not None:
        code = dedent(selected["code"]).strip()
        chatter_chars = len(visible[: selected.start()].strip()) + len(
            visible[selected.end() :].strip()
        )
        return ParsedAction(code, bool(chatter_chars), chatter_chars, True, text)

    if not blocks:
        # The original source may be unfenced Python with a literal tag in a string.
        sources = (normalized, visible) if visible != normalized else (visible,)
        for source in sources:
            code = dedent(source).strip()
            if _looks_like_python(code):
                return ParsedAction(code, False, 0, False, text)

    chatter_chars = len(visible.strip())
    return ParsedAction("", bool(chatter_chars), chatter_chars, False, text)


def format_clean_code_block(code: str) -> str:
    return f"```python\n{code}\n```"


def detect_summary_leakage(text: str) -> bool:
    """Detect opening or closing summary tags outside fenced code."""
    outside_code = _FENCED_BLOCK.sub("\n", _normalize_newlines(text))
    return _SUMMARY_TAG.search(outside_code) is not None

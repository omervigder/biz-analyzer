"""JSON repair utility — fixes common LLM JSON output issues.

Handles:
- Single quotes instead of double quotes
- Trailing commas
- Unquoted property names
- Truncated JSON (attempts to close open structures)
- JavaScript-style comments
"""

from __future__ import annotations

import json
import re
import logging

logger = logging.getLogger(__name__)


def parse_llm_json(text: str) -> dict | list | None:
    """Parse JSON from LLM output with repair attempts.

    Args:
        text: Raw LLM output (may contain markdown, invalid JSON)

    Returns:
        Parsed JSON object, or None if all repair attempts fail.
    """
    # Step 1: Extract JSON from markdown code blocks
    cleaned = _extract_json_block(text)

    # Step 2: Try direct parse
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Step 3: Repair and retry
    repaired = _repair_json(cleaned)
    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        pass

    # Step 4: Try to close truncated JSON
    closed = _close_truncated(repaired)
    try:
        return json.loads(closed)
    except json.JSONDecodeError as e:
        logger.warning(f"JSON repair failed: {e}")
        return None


def _extract_json_block(text: str) -> str:
    """Extract JSON from markdown code blocks."""
    text = text.strip()
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0]
    elif "```" in text:
        parts = text.split("```")
        if len(parts) >= 3:
            text = parts[1]
        elif len(parts) == 2:
            text = parts[1]
    return text.strip()


def _repair_json(text: str) -> str:
    """Apply common JSON repairs."""
    # Remove JavaScript-style comments
    text = re.sub(r'//.*?$', '', text, flags=re.MULTILINE)
    text = re.sub(r'/\*.*?\*/', '', text, flags=re.DOTALL)

    # Fix single quotes → double quotes (careful with apostrophes in values)
    # Only replace quotes that are likely JSON structural quotes
    text = _fix_quotes(text)

    # Remove trailing commas before } or ]
    text = re.sub(r',\s*([}\]])', r'\1', text)

    # Fix unquoted property names: { key: "value" } → { "key": "value" }
    text = re.sub(r'(?<=[{,])\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*:', r' "\1":', text)

    # Fix Python-style True/False/None
    text = text.replace(': True', ': true').replace(': False', ': false').replace(': None', ': null')
    text = text.replace(':True', ':true').replace(':False', ':false').replace(':None', ':null')

    return text


def _fix_quotes(text: str) -> str:
    """Replace single quotes with double quotes for JSON keys/values."""
    result = []
    in_double_string = False
    in_single_string = False
    i = 0

    while i < len(text):
        char = text[i]

        if char == '\\' and i + 1 < len(text):
            result.append(char)
            result.append(text[i + 1])
            i += 2
            continue

        if char == '"' and not in_single_string:
            in_double_string = not in_double_string
            result.append(char)
        elif char == "'" and not in_double_string:
            if not in_single_string:
                in_single_string = True
                result.append('"')
            else:
                in_single_string = False
                result.append('"')
        else:
            # Escape double quotes inside single-quoted strings that we're converting
            if in_single_string and char == '"':
                result.append('\\"')
            else:
                result.append(char)

        i += 1

    return ''.join(result)


def _close_truncated(text: str) -> str:
    """Attempt to close truncated JSON by adding missing brackets/braces."""
    # Count open/close brackets
    open_braces = text.count('{') - text.count('}')
    open_brackets = text.count('[') - text.count(']')

    if open_braces <= 0 and open_brackets <= 0:
        return text

    # Find the last complete value
    # Truncate at the last comma or complete value
    last_comma = text.rfind(',')
    last_brace = max(text.rfind('}'), text.rfind(']'))

    if last_comma > last_brace:
        # Truncate at the last comma (remove incomplete value)
        text = text[:last_comma]

    # Check if we're in the middle of a string
    # Count unescaped quotes
    quote_count = 0
    for i, c in enumerate(text):
        if c == '"' and (i == 0 or text[i-1] != '\\'):
            quote_count += 1

    if quote_count % 2 != 0:
        # We're inside a string — close it
        text += '"'

    # Recount after potential string closure
    open_braces = text.count('{') - text.count('}')
    open_brackets = text.count('[') - text.count(']')

    # Close in reverse order of opening
    text += ']' * max(0, open_brackets)
    text += '}' * max(0, open_braces)

    return text

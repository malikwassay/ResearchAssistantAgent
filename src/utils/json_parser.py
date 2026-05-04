import json
import re
import logging

logger = logging.getLogger(__name__)


def parse_json(content: str, default: dict) -> dict:
    """
    Robustly extract and parse the first JSON object from an LLM response string.
    Falls back to `default` if parsing fails.
    """
    if not content:
        return default

    # Try direct parse first
    try:
        return json.loads(content.strip())
    except json.JSONDecodeError:
        pass

    # Try to find JSON block with regex (handles markdown code fences)
    patterns = [
        r"```json\s*([\s\S]+?)\s*```",   # ```json ... ```
        r"```\s*([\s\S]+?)\s*```",        # ``` ... ```
        r"(\{[\s\S]+\})",                 # bare { ... }
    ]
    for pattern in patterns:
        match = re.search(pattern, content)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                continue

    # Last resort: find first { ... } by bracket counting
    start = content.find("{")
    if start != -1:
        depth = 0
        for i, ch in enumerate(content[start:], start=start):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(content[start : i + 1])
                    except json.JSONDecodeError:
                        break

    logger.warning("Could not parse JSON from LLM response; using default.")
    return default

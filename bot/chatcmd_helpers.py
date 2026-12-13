import random
import re

RANDINT_TEMPLATE_RE = re.compile(r"randint\(\s*(-?\d+)\s*-\s*(-?\d+)\s*\)", re.IGNORECASE)
CHATCMD_IF_HEADER_RE = re.compile(r"^\s*(if|elif)\s+(.+?)\s*:?\s*$", re.IGNORECASE)
CHATCMD_ELSE_HEADER_RE = re.compile(r"^\s*else\s*:?\s*$", re.IGNORECASE)
CHATCMD_CONDITION_RE = re.compile(r"^\s*(.+?)\s*(>=|<=|==|!=|>|<)\s*(.+?)\s*$")


def _chat_command_response_with_randint(template: str) -> str:
    conditional_rendered = _chat_command_try_render_conditional_template(template)
    if conditional_rendered is not None:
        return conditional_rendered

    def _replace(match: re.Match[str]) -> str:
        left = int(match.group(1))
        right = int(match.group(2))
        low = min(left, right)
        high = max(left, right)
        return str(random.randint(low, high))

    return RANDINT_TEMPLATE_RE.sub(_replace, template or "")


def _chat_command_try_render_conditional_template(template: str) -> str | None:
    raw = (template or "").strip()
    if not raw:
        return ""

    lines = raw.splitlines()
    first_non_empty = next((line.strip() for line in lines if line.strip()), "")
    if not first_non_empty.lower().startswith("if "):
        return None

    branches: list[tuple[str | None, list[str]]] = []
    current_condition: str | None = None
    current_lines: list[str] = []
    saw_any_header = False

    def flush_current() -> bool:
        nonlocal current_condition, current_lines, saw_any_header
        if not saw_any_header:
            return False
        branches.append((current_condition, current_lines[:]))
        current_lines = []
        return True

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if saw_any_header:
                current_lines.append("")
            continue

        cond_match = CHATCMD_IF_HEADER_RE.fullmatch(stripped)
        if cond_match:
            if saw_any_header:
                flush_current()
            head, condition = cond_match.groups()
            if head.lower() == "elif" and not branches:
                return None
            current_condition = condition.strip()
            current_lines = []
            saw_any_header = True
            continue

        if CHATCMD_ELSE_HEADER_RE.fullmatch(stripped):
            if not saw_any_header:
                return None
            flush_current()
            current_condition = None
            current_lines = []
            saw_any_header = True
            continue

        if not saw_any_header:
            return None
        current_lines.append(stripped)

    if not flush_current():
        return None

    if not branches:
        return None

    selected_text = ""
    for condition, block_lines in branches:
        if condition is None:
            if not selected_text:
                selected_text = "\n".join(block_lines).strip()
            break
        cond_result = _chat_command_eval_condition(condition)
        if cond_result is None:
            return None
        if cond_result:
            selected_text = "\n".join(block_lines).strip()
            break

    return _chat_command_replace_randint_tokens(selected_text)


def _chat_command_eval_condition(condition: str) -> bool | None:
    match = CHATCMD_CONDITION_RE.fullmatch((condition or "").strip())
    if match is None:
        return None
    left_expr, operator, right_expr = match.groups()
    left_value = _chat_command_eval_int_expr(left_expr)
    right_value = _chat_command_eval_int_expr(right_expr)
    if left_value is None or right_value is None:
        return None

    if operator == ">":
        return left_value > right_value
    if operator == "<":
        return left_value < right_value
    if operator == ">=":
        return left_value >= right_value
    if operator == "<=":
        return left_value <= right_value
    if operator == "==":
        return left_value == right_value
    if operator == "!=":
        return left_value != right_value
    return None


def _chat_command_eval_int_expr(expr: str) -> int | None:
    raw = (expr or "").strip()
    if not raw:
        return None
    if re.fullmatch(r"-?\d+", raw):
        try:
            return int(raw)
        except ValueError:
            return None
    randint_match = RANDINT_TEMPLATE_RE.fullmatch(raw)
    if randint_match is None:
        return None
    left = int(randint_match.group(1))
    right = int(randint_match.group(2))
    low = min(left, right)
    high = max(left, right)
    return random.randint(low, high)


def _chat_command_replace_randint_tokens(text: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        left = int(match.group(1))
        right = int(match.group(2))
        low = min(left, right)
        high = max(left, right)
        return str(random.randint(low, high))

    return RANDINT_TEMPLATE_RE.sub(_replace, text or "")


def _is_chat_command_match(message_text: str, trigger: str) -> bool:
    text = (message_text or "").strip().lower()
    normalized_trigger = (trigger or "").strip().lower()
    if not text or not normalized_trigger:
        return False
    if text == normalized_trigger:
        return True
    return text.startswith(f"{normalized_trigger} ")


__all__ = [
    "_chat_command_response_with_randint",
    "_chat_command_try_render_conditional_template",
    "_chat_command_eval_condition",
    "_chat_command_eval_int_expr",
    "_chat_command_replace_randint_tokens",
    "_is_chat_command_match",
]

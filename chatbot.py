"""A rule-based terminal chatbot with safe math, mood awareness, fuzzy matching, and memory."""

from __future__ import annotations

import ast
import difflib
import operator
import random
import re
import unicodedata
from datetime import datetime
from typing import Any


EXIT_PATTERN = re.compile(r"^(?:bye|goodbye|quit|exit|see you)\b[.! ]*$", re.IGNORECASE)
NAME_SET_PATTERN = re.compile(
    r"\b(?:my name is|call me|i am called|i'm called)\s+([a-z][a-z'-]*(?:\s+[a-z][a-z'-]*){0,2})",
    re.IGNORECASE,
)
NAME_ASK_PATTERN = re.compile(r"\b(?:what is my name|what's my name|do you remember my name|who am i)\b")
NAME_FORGET_PATTERN = re.compile(r"\b(?:forget my name|reset my name|clear my name)\b")
DICE_PATTERN = re.compile(r"\broll(?:\s+a)?\s+(?:d(\d+)|die|dice)\b")
MATH_PREFIX_PATTERN = re.compile(
    r"^(?:calculate|calc|compute|solve|what is|what's|evaluate)\s+([0-9+\-*/().%\s^]+?)\s*\??$"
)
BARE_MATH_PATTERN = re.compile(r"^[\d\s+\-*/().%^]+$")
FOLLOW_UP_JOKE_PATTERN = re.compile(r"^(?:another|another one|one more|more|yes|yeah|yep|sure)[.! ]*$")

POSITIVE_MOODS = frozenset(
    {"happy", "good", "great", "awesome", "excited", "glad", "joyful", "amazing", "fine", "relaxed", "proud"}
)
NEGATIVE_MOODS = frozenset(
    {"sad", "bad", "tired", "stressed", "anxious", "angry", "upset", "lonely", "bored", "worried", "down", "exhausted"}
)

INTENTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("greeting", re.compile(r"\b(?:hello|hi|hey|good morning|good afternoon|good evening|greetings)\b")),
    ("how_are_you", re.compile(r"\b(?:how are you|how're you|how is it going|how's it going|what's up)\b")),
    ("help", re.compile(r"\b(?:help|what can you do|your features|capabilities|commands)\b")),
    ("name", re.compile(r"\b(?:what is your name|what's your name|who are you|about you)\b")),
    ("feeling", re.compile(r"\b(?:i feel|i am feeling|i'm feeling|feeling)\b(?:\s+(?:a bit|very|really|so|kind of|pretty))?\s*([a-z]+)?")),
    ("thanks", re.compile(r"\b(?:thanks|thank you|thx|appreciate it)\b")),
    ("joke", re.compile(r"\b(?:joke|make me laugh|funny|laugh)\b")),
    ("time", re.compile(r"\b(?:what time is it|current time|tell me the time|time now)\b")),
    ("date", re.compile(r"\b(?:what day is it|today's date|what is the date|what's the date|current date|date today)\b")),
    ("coin", re.compile(r"\b(?:flip a coin|toss a coin|coin flip|heads or tails)\b")),
    ("stats", re.compile(r"\b(?:stats|session info|chat history|session summary|message count)\b")),
    ("reset", re.compile(r"\b(?:reset chat|clear memory|start over|forget everything)\b")),
    ("weather", re.compile(r"\b(?:weather|forecast|temperature|raining)\b")),
)

FUZZY_KEYWORDS: dict[str, str] = {
    "hello": "greeting",
    "hey": "greeting",
    "help": "help",
    "commands": "help",
    "features": "help",
    "thanks": "thanks",
    "thank": "thanks",
    "joke": "joke",
    "funny": "joke",
    "time": "time",
    "date": "date",
    "coin": "coin",
    "weather": "weather",
    "stats": "stats",
    "reset": "reset",
}

RESPONSES: dict[str, tuple[str, ...]] = {
    "greeting": (
        "Hello! How can I help you today?",
        "Hi there! What's on your mind?",
        "Hey! Good to chat with you.",
    ),
    "how_are_you": (
        "I'm doing well, thanks for asking! What would you like to chat about?",
        "Running smoothly! How are you doing today?",
        "All systems ready. How's your day going?",
    ),
    "help": (
        "I can chat about how you're feeling, remember your name, tell jokes, share the time or date, "
        "do basic math (e.g. 'calculate (4 + 6) * 2'), flip a coin, roll dice (e.g. 'roll a d20'), "
        "or show session 'stats'. Type 'reset' to clear memory or 'bye' to exit."
    ,),
    "name": (
        "I'm RuleBot, a rule-based Python chatbot.",
        "I'm RuleBot — a lightweight chatbot powered by patterns, safe math, and a bit of memory.",
    ),
    "thanks": (
        "You're welcome!",
        "Happy to help!",
        "Anytime!",
    ),
    "joke": (
        "Why did the computer go to the doctor? It had a virus!",
        "Why do programmers prefer dark mode? Because light attracts bugs!",
        "Why was the math book sad? Because it had too many problems.",
        "I told a joke about UDP, but I'm not sure if you got it.",
        "There are 10 kinds of people in the world: those who understand binary and those who don't.",
    ),
    "weather": (
        "I'm offline, so I can't check live weather — maybe peek outside a window!",
    ),
    "fallback": (
        "I'm not sure how to respond to that yet. Try 'help' to see what I understand.",
        "Hmm, I didn't quite catch that. Type 'help' to see the things I can do.",
    ),
}

_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def clean_text(message: str) -> str:
    """Normalize user input before applying word-boundary rules."""
    normalized = unicodedata.normalize("NFKC", message).strip().lower()
    return re.sub(r"\s+", " ", normalized)


def _pick_response(options: tuple[str, ...], state: dict[str, Any], rng: random.Random) -> str:
    """Choose a response option, avoiding repeating the previous reply when possible."""
    if len(options) == 1:
        return options[0]
    last = state.get("last_response")
    candidates = [opt for opt in options if opt != last] or list(options)
    return rng.choice(candidates)


def _safe_eval_node(node: ast.AST) -> float:
    """Evaluate a restricted arithmetic AST node safely."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent is too large.")
        return float(_BINARY_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_safe_eval_node(node.operand)))
    raise ValueError("Unsupported expression.")


def evaluate_math(expression: str) -> str | None:
    """Safely evaluate a basic arithmetic expression and format the result."""
    sanitized = expression.replace("^", "**").strip()
    if not sanitized:
        return None
    try:
        tree = ast.parse(sanitized, mode="eval")
        value = _safe_eval_node(tree.body)
    except ZeroDivisionError:
        return "I can't divide by zero."
    except (SyntaxError, ValueError, OverflowError):
        return None

    if value.is_integer():
        return f"The answer is {int(value)}."
    return f"The answer is {value:.4f}".rstrip("0").rstrip(".") + "."


def _fuzzy_intent(text: str) -> str | None:
    """Match a single mistyped word against known intent keywords."""
    words = re.findall(r"[a-z]+", text)
    if not words:
        return None
    for word in words:
        if len(word) < 3:
            continue
        matches = difflib.get_close_matches(word, FUZZY_KEYWORDS.keys(), n=1, cutoff=0.78)
        if matches:
            return FUZZY_KEYWORDS[matches[0]]
    return None


def _feeling_response(mood: str | None, state: dict[str, Any]) -> str:
    """Return a mood-aware response and record the mood."""
    if mood:
        state["last_mood"] = mood
    if mood in POSITIVE_MOODS:
        return f"I'm glad to hear you're feeling {mood}! What's making your day go well?"
    if mood in NEGATIVE_MOODS:
        return f"I'm sorry you're feeling {mood}. Want to talk about it, or would a joke help?"
    if mood:
        return f"Thanks for telling me you're feeling {mood}. Would you like to say a little more about it?"
    return "Thanks for telling me. Would you like to say a little more about it?"


def _record(state: dict[str, Any], intent: str, reply: str) -> str:
    """Update conversation state metadata and return the reply."""
    state["last_intent"] = intent
    state["last_response"] = reply
    return reply


def _format_stats(state: dict[str, Any]) -> str:
    """Summarize the current session state."""
    name = state.get("user_name") or "not set"
    count = state.get("message_count", 0)
    last_mood = state.get("last_mood") or "not shared"
    last_intent = state.get("last_intent") or "none"
    return (
        f"Session stats — messages: {count}, name: {name}, "
        f"last mood: {last_mood}, last topic: {last_intent}."
    )


def respond(
    message: str,
    state: dict[str, Any],
    now: datetime | None = None,
    rng: random.Random | None = None,
) -> str:
    """Return a response for one message and update the conversation state."""
    picker = rng or random.Random()
    text = clean_text(message)
    if not text:
        return "I didn't catch that. Try typing a message, or 'help' to see what I can do."

    state["message_count"] = int(state.get("message_count", 0)) + 1

    # Context-aware follow-up after a joke.
    if state.get("last_intent") == "joke" and FOLLOW_UP_JOKE_PATTERN.fullmatch(text):
        reply = _pick_response(RESPONSES["joke"], state, picker)
        return _record(state, "joke", reply)

    # Name recall, forget, and set.
    if NAME_FORGET_PATTERN.search(text):
        state.pop("user_name", None)
        return _record(state, "name_forget", "Okay, I've forgotten your name.")

    if NAME_ASK_PATTERN.search(text):
        if state.get("user_name"):
            return _record(state, "name_recall", f"Your name is {state['user_name']}!")
        return _record(state, "name_recall", "I don't know your name yet. Tell me with 'my name is ...'.")

    name_match = NAME_SET_PATTERN.search(text)
    if name_match:
        state["user_name"] = name_match.group(1).strip().title()
        return _record(state, "name_set", f"Nice to meet you, {state['user_name']}!")

    # Dice roll.
    dice_match = DICE_PATTERN.search(text)
    if dice_match:
        sides = int(dice_match.group(1)) if dice_match.group(1) else 6
        if sides < 2 or sides > 1000:
            return _record(state, "dice", "Please pick a die with between 2 and 1000 sides.")
        roll = picker.randint(1, sides)
        return _record(state, "dice", f"You rolled a {roll} on a d{sides}.")

    # Safe math evaluation.
    math_match = MATH_PREFIX_PATTERN.match(text)
    if math_match:
        math_reply = evaluate_math(math_match.group(1))
        if math_reply is not None:
            return _record(state, "math", math_reply)
    elif BARE_MATH_PATTERN.match(text) and any(op in text for op in "+-*/%^"):
        math_reply = evaluate_math(text)
        if math_reply is not None:
            return _record(state, "math", math_reply)

    # Primary regex intent matching.
    for intent, pattern in INTENTS:
        match = pattern.search(text)
        if not match:
            continue
        return _handle_intent(intent, match, state, now, picker)

    # Fuzzy fallback for small typos.
    guessed = _fuzzy_intent(text)
    if guessed is not None:
        return _handle_intent(guessed, None, state, now, picker)

    reply = _pick_response(RESPONSES["fallback"], state, picker)
    return _record(state, "fallback", reply)


def _handle_intent(
    intent: str,
    match: re.Match[str] | None,
    state: dict[str, Any],
    now: datetime | None,
    picker: random.Random,
) -> str:
    """Dispatch a matched intent to its response builder."""
    if intent == "greeting" and state.get("user_name"):
        return _record(state, intent, f"Hello again, {state['user_name']}! How can I help?")
    if intent == "time":
        current_time = now or datetime.now()
        return _record(state, intent, f"It's {current_time.strftime('%I:%M %p').lstrip('0')}.")
    if intent == "date":
        current_date = now or datetime.now()
        formatted = f"{current_date.strftime('%A, %B')} {current_date.day}, {current_date.year}"
        return _record(state, intent, f"Today is {formatted}.")
    if intent == "feeling":
        mood = match.group(1) if match and match.lastindex else None
        return _record(state, intent, _feeling_response(mood, state))
    if intent == "coin":
        result = picker.choice(("Heads", "Tails"))
        return _record(state, intent, f"I flipped a coin and got {result}!")
    if intent == "stats":
        return _record(state, intent, _format_stats(state))
    if intent == "reset":
        state.clear()
        return "Memory cleared. Let's start fresh!"

    reply = _pick_response(RESPONSES[intent], state, picker)
    return _record(state, intent, reply)


def main() -> None:
    state: dict[str, Any] = {}
    print("RuleBot: Hello! Type 'help' for ideas, 'stats' for session info, or 'bye' to end the chat.")
    while True:
        try:
            message = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print("\nRuleBot: Goodbye!")
            break

        if EXIT_PATTERN.fullmatch(clean_text(message)):
            print("RuleBot: Goodbye!")
            break
        print(f"RuleBot: {respond(message, state)}")


if __name__ == "__main__":
    main()

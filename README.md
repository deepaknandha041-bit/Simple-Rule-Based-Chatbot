# Simple Rule-Based Chatbot

A lightweight Python terminal chatbot with no third-party dependencies.

## Features

- **Input normalization & fuzzy matching** — Handles Unicode/whitespace and minor typos (e.g. `helo`, `thnks`) via `difflib`.
- **Varied, non-repeating responses** — Rotates through multiple replies for greetings, jokes, thanks, and fallbacks.
- **Conversation memory & follow-ups** — Remembers your name (`my name is Ada`, `what is my name?`, `forget my name`), tracks session `stats`, supports `reset`, and responds to follow-ups like `another` after a joke.
- **Mood-aware replies** — Responds differently to positive and negative feelings (e.g. `I feel happy`, `I'm feeling stressed`).
- **Safe built-in math** — Evaluates arithmetic expressions using Python's `ast` module (no `eval`), e.g. `calculate (4 + 6) * 2`, `15 / 2`, or `2 ^ 5`.
- **Date, time, coin flip & dice roll** — `what time is it?`, `what is the date?`, `flip a coin`, `roll a d20`.

## Run

```sh
python chatbot.py
```

*(Use `python3` instead if your system maps `python3`.)*

Type `help` to see supported topics, `stats` for session info, `reset` to clear memory, or `bye`, `quit`, or `exit` to end the conversation.

## Test

```sh
python -m unittest -v
```

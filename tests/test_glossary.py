"""GLOSSARY.md is enforced: no identifier may carry a word the glossary retires.

The glossary marks the retired words it enforces with backticks in its "Never use" column. No
identifier DEFINED in ``src/`` or ``tests/`` — a function, class, parameter, assigned name or
annotated field, so every emitted key — and no identifier-like string literal in ``src/`` (a
report key or a dotted key path, a CSV column, a flag) may carry one as a token: a part of the
name split on ``_``, ``-``, the path joiners and case changes, its plural, ``-ed`` and ``-ing``
forms counting as the word.

Prose is not held to this: a retired word can be the right one for another thing (the HAC's
cluster-robust correction, the probability of backtest overfitting), which the glossary says
where it applies.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GLOSSARY = ROOT / "GLOSSARY.md"


def _retired_words() -> set[str]:
    """The backticked words of every table row's "Never use" column."""
    words: set[str] = set()
    for line in GLOSSARY.read_text(encoding="utf-8").splitlines():
        columns = [c.strip() for c in line.strip().strip("|").split("|")]
        if not line.startswith("|") or len(columns) != 3 or set(columns[0]) <= {"-"}:
            continue
        words.update(re.findall(r"`([^`]+)`", columns[2]))
    return words


def _tokens(name: str) -> list[str]:
    """``GateCheck`` → gate, check; ``--trades-out`` → trades, out; ``n_clusters`` → n, clusters."""
    return [t.lower() for t in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", name)]


def _forms(word: str) -> set[str]:
    """The word, its plural and its ``-ed`` / ``-ing`` forms: trade → trades, traded, trading."""
    plural = f"{word[:-1]}ies" if word.endswith("y") else f"{word}s"
    stem = word[:-1] if word.endswith("e") else word
    return {word, plural, f"{stem}ed", f"{stem}ing"}


def _defined_names(tree: ast.AST) -> list[tuple[int, str]]:
    names: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                names.append((node.lineno, node.name))
            case ast.arg():
                names.append((node.lineno, node.arg))
            case ast.Name(ctx=ast.Store()):
                names.append((node.lineno, node.id))
            case ast.Attribute(ctx=ast.Store()):
                names.append((node.lineno, node.attr))
            case ast.alias(asname=str() as asname):
                names.append((node.lineno, asname))
    return names


#: A name, or names joined into a key path: ``by_target.n``, ``external:iv30``, ``iv30@NVDA``,
#: ``mae_quantiles / mfe_quantiles``.
_NAME = r"-{0,2}[A-Za-z][A-Za-z0-9_\-]*"
_IDENTIFIER_LIKE = re.compile(rf"{_NAME}(?:(?:[.:@]| / ){_NAME})*")


def _identifier_like_strings(tree: ast.AST) -> list[tuple[int, str]]:
    return [
        (node.lineno, node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and _IDENTIFIER_LIKE.fullmatch(node.value)
    ]


def test_the_glossary_names_the_words_it_enforces():
    retired = _retired_words()
    assert retired, "GLOSSARY.md marks no enforced word: the scan below would check nothing"
    assert all(re.fullmatch(r"[a-z]+", word) for word in retired), sorted(retired)


@pytest.mark.parametrize(
    ("name", "tokens"),
    [
        ("GateCheck", ["gate", "check"]),
        ("--trades-out", ["trades", "out"]),
        ("n_clusters", ["n", "clusters"]),
        ("aggregates", ["aggregates"]),  # no token is a retired word's substring match
        ("STATISTICS_VERSION", ["statistics", "version"]),
    ],
)
def test_a_name_splits_into_its_words(name, tokens):
    assert _tokens(name) == tokens


def test_a_retired_word_is_enforced_in_its_forms():
    assert _forms("trade") == {"trade", "trades", "traded", "trading"}
    assert _forms("cluster") == {"cluster", "clusters", "clustered", "clustering"}
    assert {"policy", "policies"} <= _forms("policy")


@pytest.mark.parametrize(
    ("text", "scanned"),
    [
        ("n_bars", True),
        ("--firings-out", True),
        ("by_target.mae_quantiles / mfe_quantiles", True),
        ("external:iv30", True),
        ("iv30@NVDA", True),
        ("a sentence is prose", False),
        ("1.5", False),
    ],
)
def test_a_string_is_scanned_where_it_is_a_name_or_a_key_path(text, scanned):
    assert bool(_IDENTIFIER_LIKE.fullmatch(text)) is scanned


def test_no_identifier_carries_a_retired_word():
    retired = {form for word in _retired_words() for form in _forms(word)}
    found: list[str] = []
    for folder, with_strings in (("src", True), ("tests", False)):
        for path in sorted((ROOT / folder).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            names = _defined_names(tree)
            if with_strings:
                names += _identifier_like_strings(tree)
            found += [
                f"{path.relative_to(ROOT)}:{line}: {name}"
                for line, name in names
                if retired.intersection(_tokens(name))
            ]
    assert not found, "retired words (GLOSSARY.md) in identifiers:\n" + "\n".join(found)

## Maintainability rules

**Naming and concepts**
- One word per thing: the same name in code, UI copy and docs; a name means one thing. Keep a
  glossary listing each term, its meaning and the synonyms never to use.
- A name says what the thing is. Use the domain's term before coining one. Never name something
  for its history (`legacy`, `old`, `new`, `v2`).
- One mechanism per job: a second cache, abstraction or code path covering the same ground is a
  defect. Extend or replace.
- Build nothing for needs that don't exist yet.

**Structure**
- Dependencies point one way, edge → core.
- A folder groups code by the rule that governs it and is named for that rule. No catch-all
  folders (`utils/`, `lib/`, `shared/`, `misc/`).
- No layout is frozen: every refactor re-sorts what it touches.

## Where they live in this repository

- The vocabulary is [`GLOSSARY.md`](GLOSSARY.md). Check it before naming anything; a new thing
  gets its row in the same change. `tests/test_glossary.py` reads the glossary and fails on any
  identifier (or identifier-like string in `src/`) that carries a word it retires in backticks.
- The layout and the one-way dependency order are CONTRACT.md's "module map" section; each
  package's `__init__` docstring states the rule that governs the folder.
- One home per rule. What a caller reads lives in what the wheel ships: field meanings, the
  checklist's rules, the CSV contracts and the exit codes in `src/seikan/contract.py` (`seikan
  schema`); the DSL and how to read a report in the guide (`src/seikan/reference/dsl-schema.md`).
  The engine's invariants, its stated boundaries and the module map live in CONTRACT.md; a
  mechanism in the docstring of the code that implements it; the dev loop in the README.
  Everywhere else points at the home.
- The working rules for changing the engine are [`src/seikan/CLAUDE.md`](src/seikan/CLAUDE.md).
- The change history is `CHANGELOG.md`, a git-ignored agent memo: keep it current, never track
  it, and cite it from no other tracked file.

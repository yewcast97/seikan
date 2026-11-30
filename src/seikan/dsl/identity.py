"""The canonical DSL identity: defaults filled, ``null``-valued optional fields dropped, keys
sorted, sha256 (:func:`canonical_dsl_hash`).
"""

from __future__ import annotations

import hashlib
import json

from seikan.dsl.thesis_model import Thesis
from seikan.types import JsonValue

#: A thesis DSL document as PARSED FROM JSON, before ``Thesis`` validates it — what
#: :func:`canonical_dsl_hash` normalizes and hashes.
type DslDocument = dict[str, JsonValue]


def _canonical_payload(dsl: DslDocument) -> str:
    """The exact text :func:`canonical_dsl_hash` hashes, as UTF-8 — the *normalized* thesis DSL.

    Normalizing through the ``Thesis`` model fills every default, and the dump drops every optional
    field left at ``None`` (``exclude_none``). Keys are sorted and separators compact, so key order
    and whitespace never move the identity. Raises (pydantic ``ValidationError``) on an invalid
    thesis.
    """
    normalized = Thesis.model_validate(dsl).model_dump(mode="json", exclude_none=True)
    # allow_nan=False is a backstop: the schema already refuses non-finite numbers
    # (``nodes.FiniteFloat`` says why).
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False)


def canonical_dsl_hash(dsl: DslDocument) -> str:
    """sha256 over the *normalized* thesis DSL (defaults filled, ``null``-valued optional fields
    dropped, keys sorted).

    Omitted defaults, explicit-default forms and explicit-``null`` optionals hash identically, so a
    report is bound to exactly the rules it validated. A ``None``-defaulted optional field
    contributes nothing until it is set, so adding such a field to a model, or a new node type,
    moves no existing hash; a non-``None`` default still moves every hash.
    """
    return hashlib.sha256(_canonical_payload(dsl).encode("utf-8")).hexdigest()

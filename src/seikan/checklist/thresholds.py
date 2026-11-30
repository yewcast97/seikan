"""Checklist thresholds — the only configuration a stateless reporter has.

Four thresholds (``min_n``, ``min_n_nonoverlap``, ``max_concentration``, ``max_cells``) parameterize
the ONE checklist every declared cell is graded by: no profiles, no per-cell exemptions, nothing the
caller can select into. What each check holds to them, and that none of it is a significance claim,
is ``contract.CHECKLIST_CONTRACT``. One name serves every surface: the environment variable is the
field upper-cased under the ``SEIKAN_`` prefix (``SEIKAN_MIN_N``) and sets the default; the CLI flag
is the field in kebab-case (``--min-n``) and overrides it per run. There is deliberately no config
file and no home directory — the thresholds actually used are snapshotted into every report, so a
run is fully described by its inputs.

Four sealing rules (the checklist is stamped AND bounded):

- **The canonical checklist is the floor** — every threshold's domain admits only its class default
  or STRICTER (``min_n ≥ 30``, ``max_concentration ≤ 0.6``, …), and a looser checklist is rejected
  at construction time (CLI exit 3, ``thresholds_invalid``).
  ``contract.CHECKLIST_CONTRACT["thresholds"]`` says why.
- **Every numeric field is domain-bounded** — a nonsense checklist (a negative sample floor, a
  concentration ceiling above 1) can never construct.
- **The ``SEIKAN_`` env namespace is owned**: an unknown ``SEIKAN_*`` variable — typically a typo'd
  threshold var the caller believes is active — refuses the run instead of silently falling back to
  defaults, in any letter case, since the thresholds themselves are read in any.
- **The instance is FROZEN**: the floors above are constructor-time validation, so a mutable
  settings object would let a library caller loosen the checklist after it had been checked.
  Assignment raises.
"""

from __future__ import annotations

import os

from pydantic import ConfigDict, Field, TypeAdapter, model_validator, with_config
from pydantic_settings import BaseSettings, SettingsConfigDict

from seikan.constants import MAX_DECLARED_GRID
from seikan.types import ThresholdsSnapshot

#: The environment namespace the thresholds are read from. pydantic-settings matches a variable's
#: name in any letter case, by lower-casing it; :func:`env_var_is_set` and the namespace check
#: below compare the same way.
ENV_PREFIX = "SEIKAN_"


def env_var(field: str) -> str:
    """A threshold's environment variable, as the docs and ``seikan schema`` spell it."""
    return f"{ENV_PREFIX}{field.upper()}"


def env_var_is_set(field: str) -> bool:
    """True when the threshold's variable is set, in any letter case."""
    name = env_var(field).lower()
    return any(k.lower() == name for k in os.environ)


@with_config(ConfigDict(extra="forbid"))
class _SealedSnapshot(ThresholdsSnapshot):
    """``ThresholdsSnapshot`` with an extra key refused (a plain TypedDict drops it)."""


#: The snapshot shape's validator — the seam between the settings model and the emitted
#: ``identity.thresholds`` stamp, checked at every ``snapshot()``.
_SNAPSHOT: TypeAdapter[_SealedSnapshot] = TypeAdapter(_SealedSnapshot)


class Thresholds(BaseSettings):
    """The checklist's four thresholds (``contract.CHECKLIST_CONTRACT`` says what each check
    requires)."""

    model_config = SettingsConfigDict(env_prefix=ENV_PREFIX, extra="forbid", frozen=True)

    #: ``support``'s floor on ``n``, a pool's raw (overlapping) closed-observation count.
    min_n: int = Field(default=30, ge=30)
    #: ``support``'s floor on ``n_nonoverlap``, a pool's greedy non-overlapping count: overlapping
    #: forward returns inflate the raw count, so a cell can clear ``min_n`` on a handful of distinct
    #: market episodes.
    min_n_nonoverlap: int = Field(default=8, ge=8)
    #: ``concentration``'s ceiling on every |return|-mass share it reads.
    max_concentration: float = Field(default=0.6, gt=0.0, le=0.6, allow_inf_nan=False)
    #: ``search_cap``'s ceiling on the DECLARED grid size, ``n_cells_declared``.
    max_cells: int = Field(default=MAX_DECLARED_GRID, ge=1, le=MAX_DECLARED_GRID)

    @model_validator(mode="after")
    def _reject_unknown_env(self) -> Thresholds:
        # The SEIKAN_ namespace is owned: pydantic-settings only READS declared fields from the
        # environment, so ``extra="forbid"`` alone never sees a variable that names no field, whose
        # caller believes a different checklist is active than the one that runs — refuse it, in any
        # letter case.
        known = {env_var(name) for name in type(self).model_fields}
        known_lower = {name.lower() for name in known}
        unknown = sorted(
            k
            for k in os.environ
            if k.lower().startswith(ENV_PREFIX.lower()) and k.lower() not in known_lower
        )
        if unknown:
            raise ValueError(
                f"unknown {ENV_PREFIX}* environment variable(s): {', '.join(unknown)} — the "
                f"{ENV_PREFIX} namespace belongs to the checklist thresholds (a typo'd var would "
                "silently run a different checklist than intended); known vars: "
                + ", ".join(sorted(known))
            )
        return self

    def snapshot(self) -> ThresholdsSnapshot:
        """The thresholds actually used, for the report's provenance section. A pure,
        reconstructible config: ``Thresholds(**snapshot())`` round-trips."""
        # The dump is DERIVED from the model rather than written out field by field, so a threshold
        # can never be added to the thresholds and left out of the stamp — and it is VALIDATED
        # against the sealed snapshot shape rather than cast to it, so a threshold added here
        # without its twin in ``ThresholdsSnapshot`` (or the reverse) refuses instead of drifting.
        return _SNAPSHOT.validate_python(self.model_dump(), strict=True)

    def is_canonical(self) -> bool:
        """True when every field equals its class default — the canonical checklist, no env/CLI
        overrides. Compared against ``model_fields`` defaults (never a live env-reading
        instance), so a polluted environment cannot fake canonicity. Exact equality only: a
        *stricter* override is still non-canonical (callers diff the snapshot for
        direction)."""
        return all(
            getattr(self, name) == field.default for name, field in type(self).model_fields.items()
        )

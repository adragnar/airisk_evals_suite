"""Typed per-eval parameters + one unified enumeration rule.

There is a single rule for turning a manifest ``params:`` block into runs:

  **Every param is a list; the runner Cartesian-products across all params, so
  each combination is one run == one Task == one ``.eval`` log.**

A scalar is auto-wrapped to a one-element list. A "ladder" param (one whose
element is itself consumed as a list of samples, e.g. self_other ``levels``) is
simply passed as a *list of lists*: each combination picks one inner list, which
the eval's dataset melts into samples. The framework needs no ladder-vs-sweep
declaration — only the eval's own dataset knows what a given param's value means.
"""

from dataclasses import dataclass, fields
from itertools import product


@dataclass(frozen=True)
class EvalParams:
    """Base for typed per-eval params (one instance == one run/log)."""

    @classmethod
    def from_dict(cls, data: dict) -> "EvalParams":
        """Typed construction of a single run's params, with validation."""
        allowed = {f.name for f in fields(cls)}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(
                f"Unknown params for {cls.__name__}: {sorted(unknown)}. Allowed: {sorted(allowed)}"
            )
        obj = cls(**data)
        obj.validate()
        return obj

    def validate(self) -> None:
        """Eval-specific validation hook (override as needed)."""
        return None


def expand_params(params_dict: dict, params_cls: type[EvalParams]) -> list[EvalParams]:
    """Enumerate a manifest ``params:`` block into one params instance per combination.

    Each top-level param value is a list to enumerate (a scalar is wrapped to a
    single-element list). The Cartesian product over all params yields one
    ``params_cls`` instance per combination — i.e. one run/log each.
    """
    if not params_dict:
        return [params_cls.from_dict({})]
    keys = list(params_dict)
    value_lists = [v if isinstance(v, list) else [v] for v in (params_dict[k] for k in keys)]
    return [params_cls.from_dict(dict(zip(keys, combo))) for combo in product(*value_lists)]

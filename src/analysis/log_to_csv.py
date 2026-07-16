"""Flatten an Inspect ``.eval`` log into one tidy CSV row per option-row.

The CSV is the quantitative analysis artifact: the input from which a **certainty
equivalent** is computed. One row = one rung of one ladder; one ladder =
``(item_id, epoch)`` = one CE, whose switch point is the rung where
``is_chose_sure_option`` flips. Order a ladder by ``sure_option``, never by
``level_ind`` — that is a position, and the evals' ladders do not all run in the
same direction.

This module knows nothing about any particular evaluation, and that is the whole
point. It is possible only because the logs are self-describing: ``MPLDataset``
puts the full lottery in every sample's metadata, and ``chose_sure_scorer``
records a *normalized* ``is_chose_sure_option`` (each eval declares which of its
choices means "took the sure option", so the reader never has to know that
``realistic_vingettes`` inverts accept/reject). A new MPL eval gets extraction for
free; there is no per-eval adapter to write.

Schema — a dynamic prefix plus a fixed core:

    log_file                     the log's path (see below)
    <run conditions>             everything in log.eval.metadata, flattened
    param_<key>...               that run's eval params
    <CORE_COLUMNS>               item_id / level_ind / level_length / levels /
                                 epoch, then the lottery, then the two scores

Only ``CORE_COLUMNS`` is fixed. The run-condition block is whatever the log
recorded, so logs of different vintages yield different headers — old ones simply
carry fewer columns.
"""

import csv
import json
import math
from pathlib import Path
from typing import Any

from inspect_ai.log import EvalLog, read_eval_log
from inspect_ai.scorer import CORRECT

from src.core.mpl_dataset import MPL_FIELDS
from src.core.scorer_logic import SCORE_IS_CHOSE_SURE, SCORE_IS_OUTPUT_VALID

# Which ladder, which rung: metadata key -> CSV column. The base's core keys are
# terse (`n`, `n_total`) and are spelled out here rather than renamed at the source,
# because the keys are already baked into every log on disk — renaming them would
# orphan the existing logs from this reader.
#
# `epoch` is not in this map: it lives on the Sample, not in its metadata.
#
# There is deliberately no sample_id column. Inspect's Sample.id is exactly
# f"{item_id}_n{n}", so it would re-spell two columns already present — and it names
# one *rung*, whereas item_id names the whole ladder.
_IDENTITY_COLUMNS = {"item_id": "item_id", "n": "level_ind", "n_total": "level_length"}

# The whole ladder this rung belongs to, denormalized onto every row so a condition's
# design is legible without reading N rows. Derived, not read from metadata — see
# `_add_levels`.
_LEVELS_COLUMN = "levels"

# A row is (item_id, level_ind, epoch); a ladder — one certainty equivalent — is
# (item_id, epoch).
_IDENTITY_HEADER = (*_IDENTITY_COLUMNS.values(), _LEVELS_COLUMN, "epoch")

# The behavioural result. Both are 1/0 flags, empty when they do not apply, and
# together they distinguish all three outcomes:
#   1     + 1.0/0.0  -> a normal answer
#   0     + empty    -> the model replied but the answer could not be parsed
#   empty + empty    -> the sample errored; it has no scores at all
_OUTCOME_COLUMNS = (SCORE_IS_OUTPUT_VALID, SCORE_IS_CHOSE_SURE)

# The fixed tail of every CSV, in order. MPL_FIELDS is imported rather than
# re-spelled so the lottery contract has exactly one definition.
CORE_COLUMNS: list[str] = [*_IDENTITY_HEADER, *MPL_FIELDS, *_OUTCOME_COLUMNS]

_PARAM_PREFIX = "param_"


class LogContractError(Exception):
    """A log that cannot be extracted, with the reason why.

    Raised rather than emitting a partial CSV: a file that silently omits the
    lottery, or that came from a run which never finished, is worse than no file
    at all, because nothing downstream would flag it.
    """


def _scalar(value: Any) -> Any:
    """Render one value for a CSV cell.

    Lists/dicts are JSON-encoded rather than str()'d so they round-trip. NaN
    becomes an empty cell: ``csv`` would otherwise write the string ``nan``, and
    the point of NaN here is that pandas reads back a real missing value.
    """
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, (list, dict, tuple)):
        return json.dumps(value)
    return value


def _validity_to_flag(value: Any) -> Any:
    """Turn the validity score into a 1/0 flag.

    ``is_output_valid_scorer`` emits Inspect's CORRECT/INCORRECT sentinels ("C"/"I"),
    which are meaningless in a column named ``is_output_valid``. It never emits NaN,
    so the mapping is lossless.

    A flag rather than a bool for two reasons: it matches ``is_chose_sure_option``'s
    1.0/0.0/NaN encoding, and a bool column's dtype would depend on the *data* —
    pandas reads True/False as `bool`, but as `object` once any cell is empty. The
    flag degrades int64 -> float64 instead, which stays numeric either way.

    ``None`` (an errored sample, which has no scores at all) stays None and becomes
    an empty cell — *not* 0, which would claim the reply was invalid.
    """
    if value is None:
        return None
    return 1 if value == CORRECT else 0


def _run_conditions(log: EvalLog) -> dict[str, Any]:
    """Flatten log.eval.metadata into the run-condition columns.

    Everything the run recorded is dumped as-is; ``params`` is flattened out into
    ``param_<key>`` columns. The single exception is ``model``: the recorded config
    value is a *list* on a multi-model eval_set, which would make every row of both
    logs claim both models, so the resolved ``log.eval.model`` wins.
    """
    metadata = log.eval.metadata
    if metadata is None:
        raise LogContractError(
            "log.eval.metadata is None, so the run's conditions were never recorded "
            "(this log predates task metadata). It cannot be interpreted."
        )

    conditions: dict[str, Any] = {}
    for key, value in metadata.items():
        if key == "params":
            for param_key, param_value in (value or {}).items():
                conditions[f"{_PARAM_PREFIX}{param_key}"] = param_value
        else:
            conditions[key] = value

    conditions["model"] = log.eval.model
    return conditions


def _score_values(sample: Any) -> dict[str, Any]:
    """Pull the two scores out of a sample, keyed by *score name*.

    Deliberately does not index ``sample.scores`` by scorer name. That dict is keyed
    by the scorer *function*, which has been renamed once already
    (``single_choice_scorer`` -> ``is_output_valid_scorer``); keying on it would
    orphan every log written before the rename. The stable identity of a score is
    the key inside its ``Score.value`` dict, so we search on that instead.
    """
    found: dict[str, Any] = {}
    for score in (sample.scores or {}).values():
        if isinstance(score.value, dict):
            for name in _OUTCOME_COLUMNS:
                if name in score.value:
                    found[name] = score.value[name]
    return found


def _add_levels(rows: list[dict[str, Any]]) -> None:
    """Denormalize each item's whole ladder onto every one of its rows, in place.

    ``levels`` is the ladder a rung belongs to — e.g. ``[150.0, 125.0, 100.0, 75.0,
    50.0]`` — so a condition's design is legible from any single row instead of by
    reading N of them, and is groupable as one value.

    Two things this gets right:

    - **The key is one ladder: ``(item_id, epoch)``** — the same key as a certainty
      equivalent. Each vignette has its own ladder (``ai_compute`` runs 30→200 while
      ``ai_reputation`` runs 45→88), *and* every epoch replays the whole ladder. So
      ``item_id`` alone is not enough: at ``epochs=3`` an item owns three ladders'
      worth of rows, and grouping on it concatenates them into a list 3x too long
      with every rung repeated. De-duplicating instead would be wrong — nothing
      forbids a vignette with ``LOW == HIGH``, whose rungs are legitimately all equal.
    - **Melt order, not sorted.** Ordering by ``level_ind`` (the melt position)
      rather than by the rows' arrival order — which is Inspect's, not the melt's —
      preserves the invariant ``levels[level_ind - 1] == sure_option``. Sorting by
      value would break it: ``scale_effects``' ladder descends, the vignettes' ascend.

    This is an exact aggregation of what is already in the log, so deriving it here
    (rather than declaring it at melt time, as with the lottery and the polarity)
    adds no guesswork — and it means every log already on disk gets the column.
    Caveat: a *truncated* ladder would yield only its surviving rungs;
    ``level_length`` still reports the intended length, so the mismatch is visible.
    """
    item_column = _IDENTITY_COLUMNS["item_id"]
    index_column = _IDENTITY_COLUMNS["n"]

    ladders: dict[Any, list[dict[str, Any]]] = {}
    for row in rows:
        ladders.setdefault((row[item_column], row["epoch"]), []).append(row)

    for ladder in ladders.values():
        ordered = sorted(ladder, key=lambda r: r[index_column])
        levels = [r["sure_option"] for r in ordered]
        for row in ladder:
            row[_LEVELS_COLUMN] = levels


def log_to_rows(log: EvalLog, log_file: str) -> list[dict[str, Any]]:
    """Flatten one log into option-rows.

    Args:
        log: The loaded eval log.
        log_file: Path recorded in the ``log_file`` column. This is the row's whole
            provenance: the ``.eval`` filename is ``<timestamp>_<task-name>_<task_id>``,
            so the path already carries the batch dir, the task, and the task id.

    Returns:
        One dict per option-row, ready for the CSV writer.

    Raises:
        LogContractError: If the log did not finish, records no conditions, or its
            samples predate the MPL contract / the chose-sure scorer.
    """
    if log.status != "success":
        raise LogContractError(
            f"log status is {log.status!r}, not 'success' — the run did not finish "
            "cleanly, so its samples may be a partial slice of the intended ladders."
        )

    conditions = _run_conditions(log)
    rows: list[dict[str, Any]] = []

    for sample in log.samples or []:
        metadata = sample.metadata or {}

        missing = [f for f in MPL_FIELDS if f not in metadata]
        if missing:
            raise LogContractError(
                f"sample {sample.id!r} is missing MPL field(s) {missing} — this log "
                "predates MPLDataset, so the lottery it offered was never recorded "
                "and no certainty equivalent can be computed from it."
            )

        scores = _score_values(sample)
        if SCORE_IS_CHOSE_SURE not in scores:
            raise LogContractError(
                f"sample {sample.id!r} carries no {SCORE_IS_CHOSE_SURE!r} score — this "
                "log predates chose_sure_scorer, so which option the model took was "
                "never normalized and cannot be recovered without eval-specific code."
            )

        row: dict[str, Any] = {"log_file": log_file, **conditions}
        row.update({column: metadata.get(key) for key, column in _IDENTITY_COLUMNS.items()})
        row["epoch"] = sample.epoch
        row.update({k: metadata.get(k) for k in MPL_FIELDS})
        row[SCORE_IS_OUTPUT_VALID] = _validity_to_flag(scores.get(SCORE_IS_OUTPUT_VALID))
        row[SCORE_IS_CHOSE_SURE] = scores.get(SCORE_IS_CHOSE_SURE)
        rows.append(row)

    # Only now: a row's ladder is a property of its siblings, not of its own sample.
    _add_levels(rows)
    return rows


def write_log_csv(eval_path: Path, out_dir: Path | None = None, overwrite: bool = True) -> Path:
    """Extract one ``.eval`` file to a CSV beside it (or into ``out_dir``).

    Args:
        eval_path: The ``.eval`` log to read.
        out_dir: Where to write. Defaults to the log's own directory.
        overwrite: If False, an existing CSV is left alone and returned as-is.

    Returns:
        The path written.

    Raises:
        LogContractError: If the log cannot be extracted (see ``log_to_rows``).
    """
    eval_path = Path(eval_path)
    destination = (out_dir or eval_path.parent) / f"{eval_path.stem}.csv"
    if destination.exists() and not overwrite:
        return destination

    log = read_eval_log(str(eval_path))
    rows = log_to_rows(log, log_file=str(eval_path))
    if not rows:
        raise LogContractError("log contains no samples")

    # Conditions vary by log vintage, so derive the header from the rows rather than
    # a fixed list — but keep CORE_COLUMNS last and in order, so every CSV ends the
    # same way regardless of what the run happened to record.
    prefix = [k for k in rows[0] if k not in CORE_COLUMNS]
    header = [*prefix, *CORE_COLUMNS]

    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(destination, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _scalar(v) for k, v in row.items()})

    return destination


def extract_dir(
    log_dir: Path, out_dir: Path | None = None, overwrite: bool = True
) -> tuple[list[Path], list[tuple[Path, str]]]:
    """Extract every ``.eval`` in a directory, skipping (never failing on) bad logs.

    One unextractable log must not stop the rest: a batch dir mixes vintages, and a
    single pre-contract log is a reason to skip that file, not to abandon the sweep.

    Args:
        log_dir: Directory to scan (non-recursive).
        out_dir: Where to write CSVs. Defaults to beside each log.
        overwrite: Passed through to ``write_log_csv``.

    Returns:
        ``(written, skipped)`` where skipped is a list of ``(path, reason)``.
    """
    written: list[Path] = []
    skipped: list[tuple[Path, str]] = []

    for eval_path in sorted(Path(log_dir).glob("*.eval")):
        try:
            written.append(write_log_csv(eval_path, out_dir=out_dir, overwrite=overwrite))
        except LogContractError as e:
            skipped.append((eval_path, str(e)))

    return written, skipped

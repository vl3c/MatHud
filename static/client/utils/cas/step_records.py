"""What check_steps returns for steps that are equations or inequalities: a record for each
step after the first, and the whole result with its summary."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from utils.cas.equivalence import EQUIVALENT, NOT_EQUIVALENT, UNDECIDED

LOSES = "loses_solutions"
GAINS = "gains_solutions"

# Why a step that is right for log read as ln is undecided
NATURAL_LOG_DOUBT = (
    "log is the logarithm to base 10 here, and the step is right for the natural logarithm; write ln(...)"
)

NUMERIC = "numeric"
NEITHER = "none"


def undecided(number: int, reason: str) -> Dict[str, Any]:
    return {"step": number, "verdict": UNDECIDED, "method": NEITHER, "reason": reason}


def full_result(
    records: List[Dict[str, Any]],
    verdict: str,
    first_wrong: Optional[int],
    solutions: Optional[str],
    ending: str,
    notes: List[str],
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "verdict": verdict,
        "first_wrong_step": first_wrong,
        "solutions": solutions,
        "steps": records,
        "summary": " ".join([_sentence(record) for record in records] + ([ending] if ending else [])),
    }
    if notes:
        result["notes"] = notes
    return result


def _sentence(record: Dict[str, Any]) -> str:
    number, verdict = record["step"], record["verdict"]
    if verdict == EQUIVALENT:
        note = f" ({record['note']})" if record.get("note") else ""
        return f"Step {number} follows from step {number - 1}{note}."
    if verdict == LOSES:
        return f"Step {number} loses solutions: {record['reason']}."
    if verdict == GAINS:
        return f"Step {number} gains solutions: {record['reason']}."
    if verdict == NOT_EQUIVALENT:
        return f"Step {number} does not follow from step {number - 1}: {record['reason']}."
    return f"Step {number} could not be checked against step {number - 1}: {record['reason']}."

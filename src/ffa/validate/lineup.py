"""Guardrails on the Lineup agent's choice (CLAUDE.md rules 1, 3, and 4).

The agent may only *pick* one of the optimizer's candidate lineups. It names the candidate by
number and repeats its starters; this module rejects the answer unless the two agree exactly
with a lineup code generated — so an edited lineup, an added player, or a lineup that isn't
legal for the league's slots never gets through, however it's phrased.

It also holds the agent to rule 3: keeping the optimizer's pick is "no change from
projections" and cites nothing; anything else is a deviation, which must cite at least one
evidence item about a player the deviation actually changes. Win-probability gaps alone are
never a reason — the candidates are already ranked by them.

Raised as :class:`LineupChoiceError` (a ``ValueError``), so as an ``extra_check`` on
``AgentClient.structured`` it goes through the same single repair retry as a schema failure.
"""

from collections.abc import Mapping, Sequence
from typing import Final

from ffa.agents.evidence import Evidence
from ffa.sim.lineup import is_legal_lineup
from ffa.sim.scout import EvaluatedLineup

NO_CHANGE: Final = "no_change_from_projections"
DEVIATES: Final = "deviates_from_optimizer"


class LineupChoiceError(ValueError):
    """The agent's answer is not a valid choice among the candidates it was given."""


def check_lineup_choice(
    *,
    candidate_id: int,
    starter_ids: Sequence[str],
    verdict: str,
    evidence_ids: Sequence[int],
    candidates: Sequence[EvaluatedLineup],
    slots: Sequence[str],
    positions: Mapping[str, str],
    teams: Mapping[str, str | None],
    evidence: Sequence[Evidence],
) -> None:
    """Raise :class:`LineupChoiceError` naming every problem, or return None if there are none."""
    problems: list[str] = []

    offered = frozenset().union(*(c.starters for c in candidates))
    chosen = set(starter_ids)
    if len(chosen) != len(starter_ids):
        problems.append("starter_player_ids repeats a player")
    unknown = sorted(chosen - offered)
    if unknown:
        problems.append(
            f"starter_player_ids introduces {unknown}, who no optimizer candidate starts; "
            "choose a candidate, never add a player"
        )
    elif not is_legal_lineup({p: positions[p] for p in chosen}, slots):
        problems.append(f"starter_player_ids is not a legal lineup for slots {list(slots)}")

    in_range = 0 <= candidate_id < len(candidates)
    if not in_range:
        problems.append(
            f"candidate_id {candidate_id} is not one of the {len(candidates)} optimizer "
            f"candidates (0..{len(candidates) - 1})"
        )
    elif chosen != candidates[candidate_id].starters:
        target = candidates[candidate_id].starters
        problems.append(
            f"starter_player_ids does not match candidate {candidate_id} (adds "
            f"{sorted(chosen - target)}, drops {sorted(target - chosen)}); a candidate may be "
            "chosen, never edited"
        )

    if verdict == NO_CHANGE:
        if candidate_id != 0:
            problems.append(f"{NO_CHANGE} means candidate 0, the optimizer's pick")
        if evidence_ids:
            problems.append(f"{NO_CHANGE} cites no evidence; evidence_ids must be empty")
    elif verdict == DEVIATES:
        if candidate_id == 0:
            problems.append(f"{DEVIATES} cannot choose candidate 0, the optimizer's pick")
        problems.extend(
            _deviation_problems(candidate_id, in_range, evidence_ids, candidates, teams, evidence)
        )
    else:
        problems.append(f"unknown verdict {verdict!r}")

    if problems:
        raise LineupChoiceError("; ".join(problems))


def _deviation_problems(
    candidate_id: int,
    in_range: bool,
    evidence_ids: Sequence[int],
    candidates: Sequence[EvaluatedLineup],
    teams: Mapping[str, str | None],
    evidence: Sequence[Evidence],
) -> list[str]:
    if not evidence_ids:
        return [f"{DEVIATES} must cite at least one evidence item"]
    problems: list[str] = []
    bad = sorted({i for i in evidence_ids if not 0 <= i < len(evidence)})
    if bad:
        problems.append(f"evidence ids {bad} do not exist (0..{len(evidence) - 1})")
    if len(set(evidence_ids)) != len(evidence_ids):
        problems.append("an evidence id was cited twice")
    if in_range and candidate_id != 0 and not bad:
        changed = candidates[0].starters ^ candidates[candidate_id].starters
        if not any(evidence[i].concerns(changed, teams) for i in evidence_ids):
            problems.append(
                f"no cited evidence is about a player candidate {candidate_id} changes "
                f"({sorted(changed)}); a deviation needs new information about the swap itself"
            )
    return problems

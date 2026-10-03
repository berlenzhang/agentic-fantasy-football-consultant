"""The backtest's summary report: points, win rate, calibration, where the agents help.

Everything here is code arithmetic over :class:`~ffa.backtest.replay.BacktestResult` (rule 1) —
no model writes the report. Paired comparisons report the mean weekly difference with its standard
error and call a difference real only when it's more than twice that (with at least 5 weeks):
a season is a small sample, and the report says so rather than overselling a few points.
"""

import json
import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ffa.backtest.data import blind_name
from ffa.backtest.replay import LABELS, VARIANTS, BacktestResult, Variant, WeekResult
from ffa.sim.calibration import CalibrationResult, calibration_curve

MIN_WEEKS = 5
MIN_CALLS = 10  # close calls before an accuracy rate means anything


@dataclass(frozen=True)
class VariantSummary:
    variant: Variant
    weeks: int
    points: float
    wins: int
    ties: int
    predicted: tuple[float, ...]
    won: tuple[bool, ...]

    @property
    def losses(self) -> int:
        return self.weeks - self.wins - self.ties

    @property
    def mean(self) -> float:
        return self.points / self.weeks if self.weeks else 0.0

    @property
    def win_rate(self) -> float:
        return self.wins / self.weeks if self.weeks else 0.0

    def calibration(self, bins: int = 5) -> CalibrationResult | None:
        return calibration_curve(self.predicted, self.won, n_bins=bins) if self.predicted else None


@dataclass(frozen=True)
class Paired:
    """``a`` minus ``b``, week by week, over the weeks both played."""

    a: Variant
    b: Variant
    diffs: tuple[float, ...]

    @property
    def n(self) -> int:
        return len(self.diffs)

    @property
    def total(self) -> float:
        return sum(self.diffs)

    @property
    def mean(self) -> float:
        return statistics.fmean(self.diffs) if self.diffs else 0.0

    @property
    def se(self) -> float:
        return statistics.stdev(self.diffs) / math.sqrt(self.n) if self.n > 1 else math.inf

    @property
    def better(self) -> int:
        return sum(1 for d in self.diffs if d > 0)

    @property
    def worse(self) -> int:
        return sum(1 for d in self.diffs if d < 0)

    @property
    def real(self) -> bool:
        """More than two standard errors from zero, over at least :data:`MIN_WEEKS` weeks."""
        return self.n >= MIN_WEEKS and self.mean != 0 and abs(self.mean) > 2 * self.se

    def phrase(self) -> str:
        if not self.n:
            return "no weeks in common"
        direction = "more" if self.total > 0 else "fewer" if self.total < 0 else "the same"
        amount = f"{abs(self.total):.1f} {direction}" if self.total else "the same"
        se = f", SE {self.se:.1f}" if math.isfinite(self.se) else ""
        verdict = (
            "a real difference at this sample size"
            if self.real
            else "within noise at this sample size"
        )
        return (
            f"{amount} points over {self.n} weeks ({self.mean:+.1f} a week{se}; better in "
            f"{self.better}, worse in {self.worse}): {verdict}"
        )


def summarize(result: BacktestResult) -> dict[Variant, VariantSummary]:
    out = {}
    for v in VARIANTS:
        played = [w.played[v] for w in result.weeks if v in w.played]
        if not played:
            continue
        with_wp = [p for p in played if p.win_probability is not None]
        out[v] = VariantSummary(
            v,
            len(played),
            round(sum(p.points for p in played), 2),
            sum(1 for p in played if p.won),
            sum(1 for p in played if p.tie),
            tuple(p.win_probability for p in with_wp if p.win_probability is not None),
            tuple(p.won for p in with_wp),
        )
    return out


def paired(result: BacktestResult, a: Variant, b: Variant) -> Paired:
    return Paired(
        a,
        b,
        tuple(
            round(w.played[a].points - w.played[b].points, 2)
            for w in result.weeks
            if a in w.played and b in w.played
        ),
    )


def _starters(week: WeekResult, v: Variant) -> frozenset[str]:
    return frozenset(pid for _s, pid in week.played[v].lineup if pid)


def unblinder(names: Mapping[str, str]) -> Callable[[str], str]:
    """Turns pseudonyms in agent text back into real names, for your eyes only."""
    swaps = {blind_name(pid): name for pid, name in names.items()}

    def unblind(text: str) -> str:
        for fake, real in swaps.items():
            if fake in text:
                text = text.replace(fake, real)
        return text

    return unblind


def _who(names: Mapping[str, str], ids: Sequence[str]) -> str:
    return ", ".join(names.get(p, p) for p in ids) or "—"


def findings(result: BacktestResult, names: Mapping[str, str]) -> dict[str, list[str]]:
    """Where the multi-agent version helps, where it doesn't, and where the data can't tell."""
    helps: list[str] = []
    hurts: list[str] = []
    unclear: list[str] = []

    def place(comparison: Paired, text: str) -> None:
        if comparison.real and comparison.mean > 0:
            helps.append(text)
        elif comparison.real and comparison.mean < 0:
            hurts.append(text)
        else:
            unclear.append(text)

    have = {v for w in result.weeks for v in w.played}
    if {"multi_agent", "baseline"} <= have:
        vs_base = paired(result, "multi_agent", "baseline")
        place(vs_base, f"Against the projections-only baseline: {vs_base.phrase()}.")
        changed = [
            w for w in result.weeks if _starters(w, "multi_agent") != _starters(w, "baseline")
        ]
        net = sum(w.played["multi_agent"].points - w.played["baseline"].points for w in changed)
        if not changed:
            unclear.append(
                "It never started a different lineup from the projections-only baseline. With "
                "no news feeds, inactives, or weather in a replay (see the gaps below), the "
                "injury report was nearly all it had to act on."
            )
        else:
            gains = [w.played["multi_agent"].points - w.played["baseline"].points for w in changed]
            text = (
                f"It changed the lineup from the baseline in {len(changed)} of "
                f"{len(result.weeks)} weeks; those changes gained points in "
                f"{sum(1 for g in gains if g > 0)}, lost in {sum(1 for g in gains if g < 0)}, "
                f"net {sum(gains):+.1f}."
            )
            if len(changed) < MIN_WEEKS:
                unclear.append(text + " Too few changes to generalize.")
            else:
                (helps if net > 0 else hurts if net < 0 else unclear).append(text)
    if {"multi_agent", "single_agent"} <= have:
        vs_single = paired(result, "multi_agent", "single_agent")
        place(vs_single, f"Against a single agent with the same facts: {vs_single.phrase()}.")
    if {"multi_agent", "actual"} <= have:
        vs_you = paired(result, "multi_agent", "actual")
        place(vs_you, f"Against the lineups you actually played: {vs_you.phrase()}.")

    checks = [c for w in result.weeks for c in w.close_calls]
    if checks:
        for level in ("high", "medium", "low"):
            graded = [c for c in checks if c.confidence == level and c.correct is not None]
            if not graded:
                continue
            right = sum(1 for c in graded if c.correct)
            text = (
                f"Close-call forecasts at {level} confidence picked the higher-scoring side "
                f"{right} of {len(graded)} times ({right / len(graded):.0%})."
            )
            if len(graded) >= MIN_CALLS and right / len(graded) >= 0.6:
                helps.append(text)
            elif len(graded) >= MIN_CALLS and right / len(graded) <= 0.4:
                hurts.append(text)
            else:
                unclear.append(text + " Too few to judge." * (len(graded) < MIN_CALLS))
        flips = sum(1 for c in checks if c.verdict == "coin_flip")
        if flips:
            unclear.append(f"{flips} close call(s) were coin flips: the forecasters split.")

    flagged = [w for w in result.weeks if w.skeptic and w.skeptic.get("flagged") == "True"]
    if flagged and {"multi_agent", "baseline"} <= have:
        diffs = [w.played["multi_agent"].points - w.played["baseline"].points for w in flagged]
        mean = statistics.fmean(diffs)
        text = (
            f"The Skeptic flagged the lineup in {len(flagged)} week(s); in those weeks it scored "
            f"{mean:+.1f} a week against the baseline"
        )
        if len(flagged) < 3:
            unclear.append(text + ". Too few flags to judge.")
        elif mean < 0:
            helps.append(text + ": its warnings pointed at worse lineups.")
        else:
            hurts.append(text + ": its warnings were mostly false alarms.")
    elif any(w.skeptic for w in result.weeks):
        unclear.append("The Skeptic never flagged a lineup.")
    return {"helps": helps, "hurts": hurts, "unclear": unclear}


def _fmt_wp(p: float | None) -> str:
    return f"{p:.0%}" if p is not None else "—"


def render_markdown(
    result: BacktestResult, names: Mapping[str, str], *, cost: Mapping[str, Any]
) -> str:
    unblind = unblinder(names)
    sums = summarize(result)
    lines = [
        f"# Backtest: {result.league_name}, {result.season} season",
        "",
        f"Replayed {len(result.weeks)} week(s)"
        + (f"; skipped {len(result.skipped)}" if result.skipped else "")
        + ". Decision time: 90 minutes before each week's first Sunday kickoff. Prompts "
        + ("used pseudonyms for player names." if result.blind else "used real player names."),
        "",
    ]
    # -- summary --------------------------------------------------------------------------------
    found = findings(result, names)
    lines += ["## Where the multi-agent version helps, and where it doesn't", ""]
    for title, key in (("Helps", "helps"), ("Doesn't help", "hurts"), ("Can't tell", "unclear")):
        lines.append(f"**{title}**")
        lines += [f"- {unblind(t)}" for t in found[key]] or ["- Nothing here."]
        lines.append("")
    worst = result.ledger.of("not_guaranteed")
    if worst:
        lines += [
            "**Read with care:** look-ahead could not be ruled out for: "
            + ", ".join(f"`{f.key}`" for f in worst)
            + " (details under *Look-ahead*).",
            "",
        ]

    # -- results --------------------------------------------------------------------------------
    lines += [
        "## Results",
        "",
        "| Variant | Weeks | Points | Per week | Record | Win rate | Mean predicted win | Brier |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for v, s in sums.items():
        cal = s.calibration()
        mean_pred = statistics.fmean(s.predicted) if s.predicted else None
        lines.append(
            f"| {LABELS[v]} | {s.weeks} | {s.points:.1f} | {s.mean:.1f} | "
            f"{s.wins}-{s.losses}" + (f"-{s.ties}" if s.ties else "") + f" | "
            f"{s.win_rate:.0%} | {_fmt_wp(mean_pred)} | "
            + (f"{cal.brier_score:.3f}" if cal else "—")
            + " |"
        )
    lines += [
        "",
        "Wins are counterfactual: each lineup's actual total against your opponent's actual "
        "total. DEF, K, and other unprojected slots are scored as you set them in every variant. "
        "A Brier score of 0.25 is what always guessing 50% earns; lower is better.",
        "",
        "### Paired differences",
        "",
    ]
    for a, b in (
        ("multi_agent", "baseline"),
        ("multi_agent", "single_agent"),
        ("single_agent", "baseline"),
        ("multi_agent", "actual"),
        ("baseline", "actual"),
    ):
        if a in sums and b in sums:
            lines.append(f"- {LABELS[a]} vs {LABELS[b]}: {paired(result, a, b).phrase()}.")
    lines.append("")

    # -- calibration ----------------------------------------------------------------------------
    predicted = [p for s in sums.values() for p in s.predicted]
    won = [w for s in sums.values() for w in s.won]
    if predicted:
        pooled = calibration_curve(predicted, won, n_bins=5)
        lines += [
            "## Calibration of win probabilities",
            "",
            f"All variants pooled ({len(predicted)} predictions; every lineup's win probability "
            "comes from the same simulation, so pooling checks the simulator itself). Brier "
            f"{pooled.brier_score:.3f}.",
            "",
            "| Predicted | Predictions | Mean predicted | Actually won |",
            "|---|---:|---:|---:|",
        ]
        for i, count in enumerate(pooled.bin_count):
            lo, hi = pooled.bin_edges[i], pooled.bin_edges[i + 1]
            lines.append(
                f"| {lo:.0%}-{hi:.0%} | {count} | {_fmt_wp(pooled.predicted_mean[i])} | "
                f"{_fmt_wp(pooled.observed_rate[i])} |"
            )
        lines += [
            "",
            "The simulation leaves DEF and K out on both sides (no projections model them) while "
            "real results include them, and a season is 14-17 weeks: expect wide bins.",
            "",
        ]

    # -- diagnostics ----------------------------------------------------------------------------
    changed = [
        w
        for w in result.weeks
        if {"multi_agent", "baseline"} <= set(w.played)
        and _starters(w, "multi_agent") != _starters(w, "baseline")
    ]
    if changed:
        lines += [
            "## Weeks the multi-agent lineup differed from the baseline",
            "",
            "| Week | Started | Instead of | Points vs baseline | Why |",
            "|---:|---|---|---:|---|",
        ]
        for w in changed:
            ours, base = _starters(w, "multi_agent"), _starters(w, "baseline")
            gain = w.played["multi_agent"].points - w.played["baseline"].points
            why = unblind(w.deviation or "").replace("|", "/")
            lines.append(
                f"| {w.week} | {_who(names, sorted(ours - base))} | "
                f"{_who(names, sorted(base - ours))} | {gain:+.1f} | {why} |"
            )
        lines.append("")
    checks = [(w.week, c) for w in result.weeks for c in w.close_calls]
    if checks:
        lines += [
            "## Close calls",
            "",
            "| Week | A | B | Forecast | A pts | B pts | Right? |",
            "|---:|---|---|---|---:|---:|---|",
        ]
        for week, c in checks:
            verdict = {"favor_a": "A", "favor_b": "B"}.get(c.verdict, c.verdict.replace("_", " "))
            conf = f" ({c.confidence})" if c.confidence else ""
            right = {True: "yes", False: "no", None: "—"}[c.correct]
            lines.append(
                f"| {week} | {_who(names, c.side_a)} | {_who(names, c.side_b)} | "
                f"{verdict}{conf} | {c.a_points:.1f} | {c.b_points:.1f} | {right} |"
            )
        lines.append("")
    reviewed = [w for w in result.weeks if w.skeptic]
    if reviewed:
        lines += [
            "## Skeptic",
            "",
            "| Week | Verdict | Flagged | Concern | Multi-agent vs baseline |",
            "|---:|---|---|---|---:|",
        ]
        for w in reviewed:
            review = w.skeptic or {}
            versus = (
                f"{w.played['multi_agent'].points - w.played['baseline'].points:+.1f}"
                if {"multi_agent", "baseline"} <= set(w.played)
                else "—"
            )
            concern = unblind(review.get("concern", "")).replace("|", "/")
            lines.append(
                f"| {w.week} | {review.get('verdict')} ({review.get('severity')}) | "
                f"{'yes' if review.get('flagged') == 'True' else 'no'} | {concern} | {versus} |"
            )
        lines.append("")

    # -- week by week -----------------------------------------------------------------------------
    lines += [
        "## Week by week",
        "",
        "| Week | Opponent | " + " | ".join(LABELS[v] for v in VARIANTS if v in sums) + " |",
        "|---:|---:|" + "---:|" * len(sums),
    ]
    for w in result.weeks:
        cells = []
        for v in VARIANTS:
            if v not in sums:
                continue
            p = w.played.get(v)
            cells.append(
                f"{p.points:.1f} {'W' if p.won else 'T' if p.tie else 'L'} "
                f"({_fmt_wp(p.win_probability)})"
                if p
                else "—"
            )
        lines.append(f"| {w.week} | {w.opponent_points:.1f} | " + " | ".join(cells) + " |")
    lines += ["", "Each cell: points, result, and the simulated win probability beforehand.", ""]
    if result.skipped:
        lines += ["Skipped weeks:", ""]
        lines += [f"- Week {week}: {why}" for week, why in sorted(result.skipped.items())]
        lines.append("")

    # -- look-ahead -----------------------------------------------------------------------------
    headings = {
        "not_guaranteed": "Look-ahead could not be ruled out",
        "assumed": "Assumed before the decision time (no timestamp to check)",
        "missing": "Information the live system has that a replay can't recover",
        "guaranteed": "Checked against the decision time",
    }
    lines += ["## Look-ahead", ""]
    for key, heading in headings.items():
        flags = result.ledger.of(key)  # type: ignore[arg-type]
        if not flags:
            continue
        lines += [f"**{heading}**", ""]
        for f in flags:
            times = f" (applied {f.count} times)" if f.count > 1 else ""
            lines.append(f"- `{f.key}` — {f.source}: {f.detail}{times}")
        lines.append("")

    # -- cost -----------------------------------------------------------------------------------
    lines += [
        "## Cost",
        "",
        f"${cost.get('usd', 0):.2f} over {cost.get('calls', 0)} model call(s), "
        f"{cost.get('tokens', 0)} tokens.",
        "",
        *(f"- {label}: {n} call(s)" for label, n in sorted(cost.get("by_label", {}).items())),
        "",
        "Models: " + ", ".join(f"{k} `{v}`" for k, v in result.models.items()) + ".",
        "",
    ]
    return "\n".join(lines)


def to_json(result: BacktestResult) -> str:
    """Every week's decisions and results, for your own analysis."""
    return json.dumps(
        {
            "league": result.league_name,
            "season": result.season,
            "blind": result.blind,
            "models": dict(result.models),
            "skipped": result.skipped,
            "weeks": [
                {
                    "week": w.week,
                    "decision_time": w.decision_time.isoformat(),
                    "opponent_points": w.opponent_points,
                    "played": {
                        v: {
                            "lineup": [list(pair) for pair in p.lineup],
                            "win_probability": p.win_probability,
                            "points": p.points,
                            "won": p.won,
                            "tie": p.tie,
                            "note": p.note,
                        }
                        for v, p in w.played.items()
                    },
                    "close_calls": [
                        {
                            "kind": c.kind,
                            "side_a": list(c.side_a),
                            "side_b": list(c.side_b),
                            "verdict": c.verdict,
                            "confidence": c.confidence,
                            "a_points": c.a_points,
                            "b_points": c.b_points,
                        }
                        for c in w.close_calls
                    ],
                    "skeptic": dict(w.skeptic) if w.skeptic else None,
                    "deviation": w.deviation,
                    "notes": list(w.notes),
                }
                for w in result.weeks
            ],
            "look_ahead": [
                {
                    "key": f.key,
                    "source": f.source,
                    "guarantee": f.guarantee,
                    "detail": f.detail,
                    "count": f.count,
                }
                for f in result.ledger.flags()
            ],
        },
        indent=2,
    )

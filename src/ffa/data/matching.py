"""Match news items to Sleeper players, with a confidence score.

Deterministic string matching only (CLAUDE.md rule 1): no model decides who an article
is about. Three paths, from most to least certain:

1. The source already knows the Sleeper id -> confidence 1.0.
2. The source gives structured player fields (the official injury report): match on
   ``gsis_id`` if Sleeper has one, else on name plus team. Team codes and name suffixes
   are normalized (``LA`` is ``LAR``; ``Jr.`` is ignored).
3. Free text (RSS): find full names, then fuzzy-misspelled names, then bare surnames
   that a team mention backs up. A bare surname is trusted only when it is capitalized
   and not the tail of someone else's name ("Jalen Carter" is not "Michael Carter").

Confidence = a base score by how the name matched, +0.15 if the item mentions the
player's team (or comes from that team's feed), -0.25 if it is about one or two other
teams and not his (a roundup naming many teams says nothing), -0.30 if the name is
shared by several players and nothing separates them.
Two candidates for one mention within 0.10 of each other are reported as ambiguous,
not guessed at.

The index holds fantasy-position players on an NFL team, plus any ``always_include`` ids
(a rostered player who was just cut has no team but still matters to his owner).
"""

import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import NamedTuple

from rapidfuzz import fuzz, process

from ffa.data.news import PlayerHints, RawNewsItem
from ffa.data.teams import TEAM_WORDS, TEAMS, normalize_team
from ffa.sleeper.models import Player

MIN_CONFIDENCE = 0.60  # default cut-off for "this item is about that player"
WEAK_FLOOR = 0.30  # candidates weaker than this are noise, not worth reporting

FANTASY_POSITIONS = frozenset({"QB", "RB", "WR", "TE", "K"})
_DEFENSE_WORDS = frozenset({"D/ST", "DST", "DEF", "DEFENSE", "D"})
_SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv", "v"})

EXACT_NAME = 0.85
SURNAME_ONLY = 0.45
FUZZY_MIN_SIMILARITY = 90.0  # rapidfuzz ratio, 0-100
FUZZY_FLOOR, FUZZY_CEILING = 0.55, 0.85
TEAM_EVIDENCE = 0.15
TEAM_CONFLICT = 0.25
SHARED_NAME_PENALTY = 0.30
AMBIGUITY_MARGIN = 0.10

# Words that may sit in front of a bare surname without being someone's first name.
_TITLES = frozenset(
    {"qb", "rb", "wr", "te", "k", "de", "dt", "lb", "cb", "ol", "ot", "og", "dl", "db"}
)
MAX_CONFLICT_TEAMS = 2

_WORD = re.compile(r"[^\W_]+(?:['\u2019.\-][^\W_]+)*")
_CAP_WORD = r"[A-ZÀ-Þ][^\W_]*(?:['\u2019.\-][^\W_]+)*\.?"
_CAP_RUN = re.compile(rf"{_CAP_WORD}(?:\s+{_CAP_WORD})+")


def tokenize(text: str) -> list[str]:
    """Lowercase, accent-free words with ``.`` and ``'`` dropped and hyphens split.

    ``"A.J. Brown"`` -> ``["aj", "brown"]``; ``"Amon-Ra St. Brown"`` ->
    ``["amon", "ra", "st", "brown"]``. Names and text go through the same function, so
    they line up token for token.
    """
    decomposed = unicodedata.normalize("NFKD", text)
    plain = "".join(c for c in decomposed if not unicodedata.combining(c)).lower()
    plain = re.sub(r"[.'\u2019`]", "", plain)
    return re.sub(r"[^a-z0-9]+", " ", plain).split()


class Word(NamedTuple):
    token: str
    capitalized: bool
    joined: bool  # only whitespace separates it from the previous word (no ".", ",", ":" ...)


def tokenize_cased(text: str) -> list[Word]:
    """Like :func:`tokenize`, but each token also says if its word was capitalized and
    whether it directly follows the previous word (so "Honors. Walker" is two sentences)."""
    out: list[Word] = []
    previous_end: int | None = None
    for found in _WORD.finditer(text):
        joined = previous_end is not None and not text[previous_end : found.start()].strip()
        capitalized = found.group()[:1].isupper()
        for k, token in enumerate(tokenize(found.group())):
            out.append(Word(token, capitalized, joined if k == 0 else True))
        previous_end = found.end()
    return out


def name_key(name: str) -> str:
    """A player's name as a lookup key: tokenized, with a trailing Jr/Sr/II/III dropped."""
    tokens = tokenize(name)
    while len(tokens) > 1 and tokens[-1] in _SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


@dataclass(frozen=True)
class Match:
    player_id: str
    confidence: float
    method: str


@dataclass(frozen=True)
class MatchOutcome:
    """Every scored candidate (weak ones included), plus why anything was left unresolved."""

    matches: list[Match]
    notes: list[str]


@dataclass(frozen=True)
class _Mention:
    span: str
    player_ids: list[str]
    base: float
    kind: str  # exact | fuzzy | surname | team_defense


class Matcher:
    def __init__(
        self, players: Mapping[str, Player], *, always_include: Iterable[str] = ()
    ) -> None:
        keep = set(always_include)
        self._known = set(players)
        self._team_of: dict[str, str | None] = {}
        self._position_of: dict[str, str | None] = {}
        self._label: dict[str, str] = {}
        self._first_name: dict[str, str] = {}
        self._by_name: dict[str, list[str]] = defaultdict(list)
        self._by_surname: dict[str, list[str]] = defaultdict(list)
        self._by_gsis: dict[str, str] = {}
        self._names_by_team: dict[str, set[str]] = defaultdict(set)
        self._defense_phrases: dict[str, str] = {}  # "chiefs defense" -> player id "KC"

        for pid, player in players.items():
            team = normalize_team(player.team)
            if player.position == "DEF":
                self._index_defense(pid, player)
                continue
            fantasy = player.position in FANTASY_POSITIONS or any(
                p in FANTASY_POSITIONS for p in player.fantasy_positions
            )
            if not (fantasy and (team is not None or pid in keep)):
                continue
            key = name_key(player.display_name)
            if " " not in key:
                continue
            self._team_of[pid] = team
            self._position_of[pid] = player.position
            self._label[pid] = player.display_name
            self._first_name[pid] = key.split(" ", 1)[0]
            self._by_name[key].append(pid)
            self._by_surname[key.rsplit(" ", 1)[-1]].append(pid)
            if team:
                self._names_by_team[team].add(key)
            if player.gsis_id:
                self._by_gsis[player.gsis_id] = pid
        self._name_keys = list(self._by_name)

    def _index_defense(self, pid: str, player: Player) -> None:
        code = normalize_team(player.team) or normalize_team(pid)
        if code is None or code not in TEAMS:
            return
        self._team_of[pid] = code
        self._label[pid] = player.display_name
        city, nickname = TEAMS[code]
        for team_word in (nickname, city):
            for tail in ("defense", "dst", "d st"):
                self._defense_phrases[f"{' '.join(tokenize(team_word))} {tail}"] = pid

    def match_defense(self, team_or_name: str | None) -> MatchOutcome:
        """A team defense by its team: Sleeper's defense players use the team code as their id
        and have no full name, so they can't be matched by name like everyone else."""
        code = normalize_team(team_or_name)
        if code is None and team_or_name:  # "Bills D/ST", "Chiefs Defense"
            words = [w for w in team_or_name.split() if w.upper() not in _DEFENSE_WORDS]
            code = normalize_team(" ".join(words))
        if code is not None and self._team_of.get(code) == code:
            return MatchOutcome([Match(code, 0.99, "defense team")], [])
        return MatchOutcome([], [f"no team defense for {team_or_name!r}"])

    # -- entry point ------------------------------------------------------------

    def match(self, raw: RawNewsItem) -> MatchOutcome:
        if raw.player_id is not None:
            if raw.player_id in self._known:
                return MatchOutcome([Match(raw.player_id, 1.0, "source_id")], [])
            return MatchOutcome([], [f"source named an unknown player id {raw.player_id!r}"])
        if raw.hints is not None:
            return self._match_hints(raw.hints)
        return self._match_text(raw)

    # -- structured hints (the official injury report, and any other structured source) --

    def match_hints(self, hints: PlayerHints) -> MatchOutcome:
        """Match structured player fields directly, without a ``RawNewsItem`` wrapper.

        The public entry point for sources that already have name/team/position/gsis_id
        fields (a projections CSV, an nflverse stats row) but nothing else `match()` needs.
        """
        return self._match_hints(hints)

    def _match_hints(self, hints: PlayerHints) -> MatchOutcome:
        if hints.gsis_id and hints.gsis_id in self._by_gsis:
            return MatchOutcome([Match(self._by_gsis[hints.gsis_id], 0.98, "gsis_id")], [])
        if not hints.name:
            return MatchOutcome([], ["no player name or usable id in the source's fields"])

        team = normalize_team(hints.team)
        key = name_key(hints.name)
        candidates = self._by_name.get(key, [])
        if candidates:
            return self._pick(hints, team, candidates)

        # A near-miss spelling, checked only among the named team's players.
        if team and self._names_by_team.get(team):
            hit = process.extractOne(
                key,
                list(self._names_by_team[team]),
                scorer=fuzz.ratio,
                score_cutoff=FUZZY_MIN_SIMILARITY,
            )
            if hit is not None:
                found = [p for p in self._by_name[hit[0]] if self._team_of[p] == team]
                if len(found) == 1:
                    return MatchOutcome([Match(found[0], 0.80, "fuzzy+team")], [])
        where = f" on {team}" if team else ""
        return MatchOutcome([], [f"no indexed player named {hints.name!r}{where}"])

    def _pick(self, hints: PlayerHints, team: str | None, candidates: list[str]) -> MatchOutcome:
        on_team = [p for p in candidates if team and self._team_of[p] == team]
        if len(on_team) == 1:
            return MatchOutcome([Match(on_team[0], 0.95, "name+team")], [])
        pool = on_team or candidates
        by_position = [p for p in pool if hints.position and self._position_of[p] == hints.position]
        if len(by_position) == 1:
            return MatchOutcome([Match(by_position[0], 0.93, "name+team+position")], [])
        if len(pool) == 1:
            # Name matches one player, but his team is not the one the source gave.
            confidence, method = (0.65, "name(team differs)") if team else (0.80, "name")
            return MatchOutcome([Match(pool[0], confidence, method)], [])
        names = ", ".join(sorted(self._label[p] for p in pool))
        return MatchOutcome([], [f"ambiguous name {hints.name!r}: {names}"])

    # -- free text (RSS) -------------------------------------------------------------

    def _match_text(self, raw: RawNewsItem) -> MatchOutcome:
        text = f"{raw.headline}. {raw.summary}"
        words = tokenize_cased(text)
        feed_team = normalize_team(raw.team_hint)
        mentions, text_teams = self._find_mentions(text, words, feed_team)
        evidence_teams = text_teams | ({feed_team} if feed_team else set())

        notes: list[str] = []
        best: dict[str, Match] = {}
        for mention in mentions:
            scored = sorted(
                (
                    self._score(mention, pid, text_teams, evidence_teams)
                    for pid in mention.player_ids
                ),
                key=lambda m: m.confidence,
                reverse=True,
            )
            top = scored[0]
            runner_up = next((m for m in scored[1:] if m.player_id != top.player_id), None)
            if (
                runner_up is not None
                and runner_up.confidence >= WEAK_FLOOR
                and top.confidence - runner_up.confidence < AMBIGUITY_MARGIN
            ):
                a, b = self._label[top.player_id], self._label[runner_up.player_id]
                notes.append(f"ambiguous mention {mention.span!r}: {a} or {b}")
                continue
            if top.confidence >= WEAK_FLOOR and (
                top.player_id not in best or top.confidence > best[top.player_id].confidence
            ):
                best[top.player_id] = top
        matches = sorted(best.values(), key=lambda m: m.confidence, reverse=True)
        return MatchOutcome(matches, notes)

    def _score(
        self, mention: _Mention, pid: str, text_teams: set[str], evidence_teams: set[str]
    ) -> Match:
        team = self._team_of[pid]
        evidence = mention.kind == "team_defense" or (team is not None and team in evidence_teams)
        # "About other teams" only means something when the item is about one or two of them.
        conflict = not evidence and 1 <= len(text_teams) <= MAX_CONFLICT_TEAMS
        confidence = mention.base
        confidence += TEAM_EVIDENCE if evidence else 0.0
        confidence -= TEAM_CONFLICT if conflict else 0.0
        if len(mention.player_ids) > 1 and not evidence:
            confidence -= SHARED_NAME_PENALTY
        method = mention.kind + ("+team" if evidence and mention.kind != "team_defense" else "")
        return Match(pid, round(max(0.0, min(1.0, confidence)), 4), method)

    def _find_mentions(
        self, text: str, words: list[Word], feed_team: str | None
    ) -> tuple[list[_Mention], set[str]]:
        tokens = [w.token for w in words]
        mentions: list[_Mention] = []
        name_taken = [False] * len(tokens)  # tokens that are part of a player's name
        taken = [False] * len(tokens)  # ... or of a "<team> defense" phrase

        # 1. Whole names (and "<team> defense"), longest phrase first.
        for size in (4, 3, 2):
            for i in range(len(tokens) - size + 1):
                if any(taken[i : i + size]):
                    continue
                phrase = " ".join(tokens[i : i + size])
                if phrase in self._by_name:
                    mentions.append(_Mention(phrase, self._by_name[phrase], EXACT_NAME, "exact"))
                    name_taken[i : i + size] = [True] * size
                elif phrase in self._defense_phrases:
                    defense = self._defense_phrases[phrase]
                    mentions.append(_Mention(phrase, [defense], EXACT_NAME, "team_defense"))
                else:
                    continue
                taken[i : i + size] = [True] * size

        # Teams the item talks about; a city inside a name ("Dallas Goedert") does not count.
        text_teams = self._teams_mentioned(tokens, name_taken)
        evidence_teams = text_teams | ({feed_team} if feed_team else set())

        # 2. Misspelled names: capitalized runs that are close to, but not, a known name.
        seen_keys = {m.span for m in mentions}
        fuzzy: dict[str, tuple[float, str]] = {}
        for run in _CAP_RUN.findall(text):
            run_words = run.split()
            for size in (2, 3):
                for i in range(len(run_words) - size + 1):
                    key = name_key(" ".join(run_words[i : i + size]))
                    if not key or key in self._by_name or key in seen_keys:
                        continue
                    hit = process.extractOne(
                        key, self._name_keys, scorer=fuzz.ratio, score_cutoff=FUZZY_MIN_SIMILARITY
                    )
                    if hit is not None and hit[1] > fuzzy.get(hit[0], (0.0, ""))[0]:
                        fuzzy[hit[0]] = (hit[1], key)
        for choice, (similarity, key) in fuzzy.items():
            share = (similarity - FUZZY_MIN_SIMILARITY) / (100.0 - FUZZY_MIN_SIMILARITY)
            base = FUZZY_FLOOR + (FUZZY_CEILING - FUZZY_FLOOR) * share
            mentions.append(_Mention(key, self._by_name[choice], base, "fuzzy"))

        # 3. A bare surname counts only when it is capitalized, a team mention points at
        #    that player, and it is not someone else's name. "Jalen Carter" is not Michael
        #    Carter, and neither is a later bare "Carter" in the same article.
        strangers = {
            w.token
            for i, w in enumerate(words)
            if not taken[i]
            and w.token in self._by_surname
            and not any(self._fits_before(words, i, p) for p in self._by_surname[w.token])
        }
        for i, word in enumerate(words):
            token = word.token
            if (
                taken[i]
                or not word.capitalized
                or len(token) < 3
                or token not in self._by_surname
                or token in strangers
            ):
                continue
            backed = [p for p in self._by_surname[token] if self._team_of[p] in evidence_teams]
            if backed:
                mentions.append(_Mention(token, backed, SURNAME_ONLY, "surname"))
        return mentions, text_teams

    def _fits_before(self, words: list[Word], i: int, pid: str) -> bool:
        """Could the capitalized word before position ``i`` belong to this player's name?

        "Jalen Carter" must not become Michael Carter; "Ken Walker" may be Kenneth Walker.
        """
        if i == 0 or not words[i].joined or not words[i - 1].capitalized:
            return True
        before = words[i - 1].token
        if before in TEAM_WORDS or before in _TITLES:  # "Titans Carter", "QB Williams"
            return True
        first = self._first_name[pid]
        return before.startswith(first) or first.startswith(before)

    @staticmethod
    def _teams_mentioned(tokens: list[str], skip: list[bool]) -> set[str]:
        found: set[str] = set()
        for size in (1, 2):  # nicknames and cities; the longest city is two words
            for i in range(len(tokens) - size + 1):
                if any(skip[i : i + size]):
                    continue
                code = TEAM_WORDS.get(" ".join(tokens[i : i + size]))
                if code:
                    found.add(code)
        return found

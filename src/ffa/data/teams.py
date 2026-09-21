"""NFL team names, and normalizing the many ways sources spell a team.

Canonical codes are Sleeper's (``LAR``, ``WAS``, ``LV``), because every player id and
team we join against comes from Sleeper. Other sources disagree: the nflverse injury
file says ``LA`` for the Rams, and Sleeper still carries ``OAK`` on old players.
"""

# code -> (city, nickname)
TEAMS: dict[str, tuple[str, str]] = {
    "ARI": ("Arizona", "Cardinals"),
    "ATL": ("Atlanta", "Falcons"),
    "BAL": ("Baltimore", "Ravens"),
    "BUF": ("Buffalo", "Bills"),
    "CAR": ("Carolina", "Panthers"),
    "CHI": ("Chicago", "Bears"),
    "CIN": ("Cincinnati", "Bengals"),
    "CLE": ("Cleveland", "Browns"),
    "DAL": ("Dallas", "Cowboys"),
    "DEN": ("Denver", "Broncos"),
    "DET": ("Detroit", "Lions"),
    "GB": ("Green Bay", "Packers"),
    "HOU": ("Houston", "Texans"),
    "IND": ("Indianapolis", "Colts"),
    "JAX": ("Jacksonville", "Jaguars"),
    "KC": ("Kansas City", "Chiefs"),
    "LAC": ("Los Angeles", "Chargers"),
    "LAR": ("Los Angeles", "Rams"),
    "LV": ("Las Vegas", "Raiders"),
    "MIA": ("Miami", "Dolphins"),
    "MIN": ("Minnesota", "Vikings"),
    "NE": ("New England", "Patriots"),
    "NO": ("New Orleans", "Saints"),
    "NYG": ("New York", "Giants"),
    "NYJ": ("New York", "Jets"),
    "PHI": ("Philadelphia", "Eagles"),
    "PIT": ("Pittsburgh", "Steelers"),
    "SEA": ("Seattle", "Seahawks"),
    "SF": ("San Francisco", "49ers"),
    "TB": ("Tampa Bay", "Buccaneers"),
    "TEN": ("Tennessee", "Titans"),
    "WAS": ("Washington", "Commanders"),
}

# Other spellings of a code, mapped to the canonical one.
CODE_ALIASES: dict[str, str] = {
    "LA": "LAR",
    "STL": "LAR",
    "OAK": "LV",
    "SD": "LAC",
    "SDG": "LAC",
    "WSH": "WAS",
    "JAC": "JAX",
    "ARZ": "ARI",
    "GNB": "GB",
    "KAN": "KC",
    "NWE": "NE",
    "NOR": "NO",
    "SFO": "SF",
    "TAM": "TB",
    "LVR": "LV",
}

# Cities shared by two teams cannot identify one.
_SHARED_CITIES = frozenset({"Los Angeles", "New York"})

# Words a headline uses for a team: nickname, and city when it is unambiguous.
# Keys are lowercase, punctuation-free, space-separated (the matcher's token form).
TEAM_WORDS: dict[str, str] = {}
for _code, (_city, _nickname) in TEAMS.items():
    TEAM_WORDS[_nickname.lower()] = _code
    if _city not in _SHARED_CITIES:
        TEAM_WORDS[_city.lower()] = _code


def normalize_team(value: str | None) -> str | None:
    """Return the canonical team code for a code, alias, nickname, or city, else None."""
    if not value:
        return None
    text = value.strip()
    upper = text.upper()
    if upper in TEAMS:
        return upper
    if upper in CODE_ALIASES:
        return CODE_ALIASES[upper]
    lowered = text.lower()
    if lowered in TEAM_WORDS:
        return TEAM_WORDS[lowered]
    for code, (city, nickname) in TEAMS.items():  # "Kansas City Chiefs", "Chiefs"
        if lowered in (f"{city} {nickname}".lower(), nickname.lower()):
            return code
    return None

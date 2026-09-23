"""Where each NFL venue is, for weather forecasts, keyed by nflverse's ``stadium_id``.

Hand-entered from public maps (2026-09-23), to about 0.01°: well within a forecast grid cell,
which is all a wind or rain forecast needs. The ids are every one that appears in nflverse's
2026 schedule; a venue missing here simply gets no forecast (reported, never guessed). Several
ids are reused across renamings (``HOU00`` is still labeled "Reliant Stadium"), which is fine:
only the location matters.
"""

from collections.abc import Mapping

# stadium_id -> (latitude, longitude)
STADIUMS: Mapping[str, tuple[float, float]] = {
    "ATL97": (33.755, -84.401),  # Mercedes-Benz Stadium
    "BAL00": (39.278, -76.623),  # M&T Bank Stadium
    "BOS00": (42.091, -71.264),  # Gillette Stadium
    "BUF00": (42.774, -78.787),  # Highmark Stadium
    "CAR00": (35.226, -80.853),  # Bank of America Stadium
    "CHI98": (41.862, -87.617),  # Soldier Field
    "CIN00": (39.095, -84.516),  # Paycor Stadium
    "CLE00": (41.506, -81.700),  # Huntington Bank Field
    "DAL00": (32.748, -97.093),  # AT&T Stadium
    "DEN00": (39.744, -105.020),  # Empower Field at Mile High
    "DET00": (42.340, -83.046),  # Ford Field
    "GNB00": (44.501, -88.062),  # Lambeau Field
    "HOU00": (29.685, -95.411),  # NRG Stadium
    "IND00": (39.760, -86.164),  # Lucas Oil Stadium
    "JAX00": (30.324, -81.637),  # EverBank Stadium
    "KAN00": (39.049, -94.484),  # GEHA Field at Arrowhead Stadium
    "LAX01": (33.953, -118.339),  # SoFi Stadium
    "LON00": (51.556, -0.280),  # Wembley Stadium
    "LON02": (51.604, -0.066),  # Tottenham Hotspur Stadium
    "MAD01": (40.453, -3.688),  # Santiago Bernabéu
    "MEL00": (-37.820, 144.983),  # Melbourne Cricket Ground
    "MEX00": (19.303, -99.150),  # Estadio Banorte (Azteca)
    "MIA00": (25.958, -80.239),  # Hard Rock Stadium
    "MIN01": (44.974, -93.258),  # U.S. Bank Stadium
    "MUN01": (48.219, 11.625),  # Allianz Arena
    "NAS00": (36.166, -86.771),  # Nissan Stadium
    "NOR00": (29.951, -90.081),  # Caesars Superdome
    "NYC01": (40.814, -74.074),  # MetLife Stadium
    "PAR00": (48.924, 2.360),  # Stade de France
    "PHI00": (39.901, -75.168),  # Lincoln Financial Field
    "PHO00": (33.528, -112.263),  # State Farm Stadium
    "PIT00": (40.447, -80.016),  # Acrisure Stadium
    "RIO00": (-22.912, -43.230),  # Maracanã
    "SEA00": (47.595, -122.332),  # Lumen Field
    "SFO01": (37.403, -121.970),  # Levi's Stadium
    "TAM00": (27.976, -82.503),  # Raymond James Stadium
    "VEG00": (36.091, -115.184),  # Allegiant Stadium
    "WAS00": (38.908, -76.865),  # Northwest Stadium
}

# Venue names checked before the id. nflverse sometimes files a relocated "home" game under the
# home team's usual id (the 2026 schedule lists a Jaguars home game at Tottenham Hotspur Stadium
# as JAX00), so the name wins whenever it names a venue listed here.
_BY_NAME: Mapping[str, str] = {
    "Wembley Stadium": "LON00",
    "Tottenham Hotspur Stadium": "LON02",
    "Bernabeu": "MAD01",
    "Melbourne Cricket Ground": "MEL00",
    "Estadio Banorte": "MEX00",
    "FC Bayern Munich Stadium": "MUN01",
    "Stade de France": "PAR00",
    "Maracana Stadium": "RIO00",
}


def locate(stadium_id: str, stadium: str) -> tuple[float, float] | None:
    """Coordinates for a venue, or None if it isn't listed (no forecast, rather than a guess)."""
    return STADIUMS.get(_BY_NAME.get(stadium, stadium_id))

"""Utility helpers for query parsing and text formatting."""

from __future__ import annotations

import re
from typing import List, Optional


TEAM_ALIASES = {
    "csk": "Chennai Super Kings",
    "rcb": "Royal Challengers Bangalore",
    "mi": "Mumbai Indians",
    "kkr": "Kolkata Knight Riders",
    "srh": "Sunrisers Hyderabad",
    "rr": "Rajasthan Royals",
    "dc": "Delhi Capitals",
    "kings xi punjab": "Kings XI Punjab",
    "kxip": "Kings XI Punjab",
    "pbks": "Punjab Kings",
}


def normalize_text(text: str) -> str:
    """Lowercase and remove extra whitespace."""
    return " ".join(text.lower().strip().split())


def extract_year(text: str) -> Optional[int]:
    """Extract a 4-digit year from a user query."""
    match = re.search(r"\b(20\d{2})\b", text)
    if match:
        return int(match.group(1))
    return None


def extract_team_names(query: str, known_teams: List[str]) -> List[str]:
    """
    Extract up to two team names from the query.

    This supports:
    - Full names from known teams
    - Short aliases like CSK, RCB, MI
    """
    q = normalize_text(query)
    found = []

    lowered_known = {team.lower(): team for team in known_teams}

    for team_lower, original in lowered_known.items():
        if team_lower in q:
            found.append(original)

    for alias, full_name in TEAM_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", q):
            for known in known_teams:
                if known.lower() == full_name.lower():
                    found.append(known)
                    break

    unique_found = []
    for team in found:
        if team not in unique_found:
            unique_found.append(team)

    return unique_found[:2]


def titlecase_name(name: str) -> str:
    """Simple name formatting helper."""
    return " ".join(part.capitalize() for part in name.split())

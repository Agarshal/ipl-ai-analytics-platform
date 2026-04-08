"""Lightweight NLP utilities for IPL chatbot parsing."""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

from app.utils import extract_team_names, extract_year, normalize_text


INTENT_KEYWORDS = {
    "top_batsman": ["runs", "top scorer", "orange cap", "top batsman", "most run"],
    "top_bowler": ["wickets", "top bowler", "purple cap", "most wicket", "bowler"],
    "top_six_hitter": ["sixes", "most six", "six hitter"],
    "top_four_hitter": ["fours", "most four", "boundaries"],
    "season_winner": ["winner", "who won", "champion", "title"],
    "head_to_head": ["compare", "vs", "versus", "head to head", "h2h"],
    "player_runs": ["runs by", "total runs", "how many runs", "player runs"],
    "prediction": ["predict", "prediction", "who will win"],
    "best_strike_rate": ["strike rate", "sr"],
    "best_economy": ["economy"],
}


def _detect_intent(text: str) -> Optional[str]:
    """Pick the most likely intent from keyword groups."""
    scores: dict[str, int] = {}
    for intent, keywords in INTENT_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text)
        if score > 0:
            scores[intent] = score
    if not scores:
        return None
    return max(scores, key=scores.get)


def _extract_player_name(user_input: str, known_players: list[str]) -> Optional[str]:
    """
    Extract player using pattern first, then known-player lookup.

    Pattern captures common phrasing like:
    - runs by Virat Kohli
    - strike rate of AB de Villiers
    """
    text = normalize_text(user_input)
    pattern = (
        r"(?:runs by|of|for|between|strike rate of|economy of|stats of)\s+"
        r"([a-zA-Z\.\s]{3,})"
    )
    match = re.search(pattern, user_input, flags=re.IGNORECASE)
    if match:
        candidate = " ".join(match.group(1).strip().split())
        if candidate:
            return candidate

    # Fallback: entity match against known players.
    lowered_map = {p.lower(): p for p in known_players}
    for p_lower in sorted(lowered_map, key=len, reverse=True):
        if p_lower and p_lower in text:
            return lowered_map[p_lower]
    return None


def parse_query(
    user_input: str,
    known_teams: Optional[list[str]] = None,
    known_players: Optional[list[str]] = None,
    last_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Parse user query into intent + entities, with light context carry-over.

    Returns:
    {
        "intent": "...",
        "player": "...",
        "team": "...",
        "teams": [...],
        "year": 2019,
        "raw_query": "..."
    }
    """
    known_teams = known_teams or []
    known_players = known_players or []
    last_context = last_context or {}

    normalized = normalize_text(user_input)
    year = extract_year(normalized)
    teams = extract_team_names(normalized, known_teams)
    player = _extract_player_name(user_input, known_players)
    intent = _detect_intent(normalized)

    # Context-aware follow-up handling, e.g. "What about 2020?"
    if intent is None and year is not None and last_context.get("intent"):
        intent = last_context.get("intent")

    if year is None and isinstance(last_context.get("year"), int):
        if any(x in normalized for x in ["same year", "that year", "same season"]):
            year = last_context["year"]

    # Carry teams in compare flows if user only mentions one team in follow-up.
    if intent in {"head_to_head", "prediction"} and len(teams) < 2:
        previous_teams = last_context.get("teams") or []
        merged = teams + [t for t in previous_teams if t not in teams]
        teams = merged[:2]

    parsed = {
        "intent": intent or "fallback",
        "player": player or last_context.get("player"),
        "team": teams[0] if teams else last_context.get("team"),
        "teams": teams if teams else (last_context.get("teams") or []),
        "year": year if year is not None else last_context.get("year"),
        "raw_query": user_input,
    }
    return parsed

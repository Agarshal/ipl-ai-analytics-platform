"""Rule-based IPL chatbot logic with optional lightweight ML prediction."""

from __future__ import annotations

import re
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, Optional

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from app.data_loader import IPLDataStore, load_ipl_data
from app.nlp_utils import parse_query


@dataclass
class ChatbotResponse:
    """Structured chatbot output."""

    text: str
    intent: str
    data: Optional[Dict[str, Any]] = None


class IPLChatbot:
    """Main chatbot service class for IPL query answering."""

    def __init__(self) -> None:
        unified_path = os.getenv("IPL_UNIFIED_CSV")
        matches_path = os.getenv("IPL_MATCHES_CSV")
        deliveries_path = os.getenv("IPL_DELIVERIES_CSV")

        # Auto-fallback to project data/IPL.csv when env vars are not set.
        if not unified_path and not matches_path and not deliveries_path:
            project_root = Path(__file__).resolve().parent.parent
            default_unified = project_root / "data" / "IPL.csv"
            if default_unified.exists():
                unified_path = str(default_unified)

        if unified_path:
            matches_path = unified_path
            deliveries_path = unified_path
        self.store: IPLDataStore = load_ipl_data(
            matches_path=matches_path,
            deliveries_path=deliveries_path,
        )
        self.known_players = sorted(
            set(self.store.deliveries["batsman"].dropna().astype(str).unique()).union(
                set(self.store.deliveries["bowler"].dropna().astype(str).unique())
            )
        )
        self.session_context: dict[str, dict[str, Any]] = {}
        self.prediction_model = self._train_winner_model()

    def get_top_batsman(self, season: Optional[int] = None) -> Dict[str, Any]:
        df = self.store.runs_by_batsman_season
        if season is not None:
            df = df[df["season"] == season]
        if df.empty:
            return {"message": "No batting data found for the requested season."}

        top = df.sort_values("runs", ascending=False).iloc[0]
        suffix = f" in IPL {int(top['season'])}" if season is None else ""
        return {
            "season": int(top["season"]),
            "player": str(top["batsman"]),
            "runs": int(top["runs"]),
            "message": f"Top batsman{suffix}: {top['batsman']} with {int(top['runs'])} runs.",
        }

    def get_top_bowler(self, season: Optional[int] = None) -> Dict[str, Any]:
        df = self.store.wickets_by_bowler_season
        if season is not None:
            df = df[df["season"] == season]
        if df.empty:
            return {"message": "No bowling data found for the requested season."}

        top = df.sort_values("wickets", ascending=False).iloc[0]
        suffix = f" in IPL {int(top['season'])}" if season is None else ""
        return {
            "season": int(top["season"]),
            "player": str(top["bowler"]),
            "wickets": int(top["wickets"]),
            "message": f"Top bowler{suffix}: {top['bowler']} with {int(top['wickets'])} wickets.",
        }

    def head_to_head(self, team1: str, team2: str) -> Dict[str, Any]:
        matches = self.store.matches
        h2h = matches[
            ((matches["team1"] == team1) & (matches["team2"] == team2))
            | ((matches["team1"] == team2) & (matches["team2"] == team1))
        ]
        if h2h.empty:
            return {"message": f"No head-to-head matches found between {team1} and {team2}."}

        winner_counts = h2h["winner"].value_counts(dropna=True).to_dict()
        team1_wins = int(winner_counts.get(team1, 0))
        team2_wins = int(winner_counts.get(team2, 0))
        total = int(len(h2h))
        return {
            "team1": team1,
            "team2": team2,
            "team1_wins": team1_wins,
            "team2_wins": team2_wins,
            "total_matches": total,
            "message": (
                f"Head-to-head {team1} vs {team2}: "
                f"{team1} won {team1_wins}, {team2} won {team2_wins} out of {total} matches."
            ),
        }

    def total_runs_by_player(self, player: str) -> Dict[str, Any]:
        deliveries = self.store.deliveries
        player_data = deliveries[deliveries["batsman"].str.lower() == player.lower()]
        if player_data.empty:
            return {"message": f"No batting data found for player '{player}'."}
        runs = int(player_data["batsman_runs"].sum())
        return {"player": player, "runs": runs, "message": f"{player} scored {runs} total IPL runs."}

    def get_top_six_hitter(self, season: Optional[int] = None) -> Dict[str, Any]:
        df = self.store.deliveries.copy()
        if season is not None:
            match_ids = set(self.store.matches[self.store.matches["season"] == season]["id"].tolist())
            df = df[df["match_id"].isin(match_ids)]
        sixes = df[df["batsman_runs"] == 6]
        if sixes.empty:
            return {"message": "No six-hitting data found for the requested season."}
        top = sixes.groupby("batsman", as_index=False)["batsman_runs"].count().rename(
            columns={"batsman_runs": "sixes"}
        ).sort_values("sixes", ascending=False).iloc[0]
        return {
            "season": season,
            "player": str(top["batsman"]),
            "sixes": int(top["sixes"]),
            "message": f"Top six-hitter: {top['batsman']} with {int(top['sixes'])} sixes.",
        }

    def get_top_four_hitter(self, season: Optional[int] = None) -> Dict[str, Any]:
        df = self.store.deliveries.copy()
        if season is not None:
            match_ids = set(self.store.matches[self.store.matches["season"] == season]["id"].tolist())
            df = df[df["match_id"].isin(match_ids)]
        fours = df[df["batsman_runs"] == 4]
        if fours.empty:
            return {"message": "No boundary data found for the requested season."}
        top = fours.groupby("batsman", as_index=False)["batsman_runs"].count().rename(
            columns={"batsman_runs": "fours"}
        ).sort_values("fours", ascending=False).iloc[0]
        return {
            "season": season,
            "player": str(top["batsman"]),
            "fours": int(top["fours"]),
            "message": f"Top four-hitter: {top['batsman']} with {int(top['fours'])} fours.",
        }

    def get_best_strike_rate(self, season: Optional[int] = None, min_balls: int = 100) -> Dict[str, Any]:
        df = self.store.deliveries.copy()
        if season is not None:
            match_ids = set(self.store.matches[self.store.matches["season"] == season]["id"].tolist())
            df = df[df["match_id"].isin(match_ids)]
        grouped = df.groupby("batsman", as_index=False).agg(
            runs=("batsman_runs", "sum"),
            balls=("batsman_runs", "count"),
        )
        grouped = grouped[grouped["balls"] >= min_balls].copy()
        if grouped.empty:
            return {"message": f"No batter has at least {min_balls} balls in the selected data."}
        grouped["strike_rate"] = (grouped["runs"] / grouped["balls"]) * 100
        top = grouped.sort_values("strike_rate", ascending=False).iloc[0]
        return {
            "season": season,
            "player": str(top["batsman"]),
            "strike_rate": float(round(top["strike_rate"], 2)),
            "balls": int(top["balls"]),
            "message": (
                f"Best strike rate: {top['batsman']} with SR {top['strike_rate']:.2f} "
                f"(min {min_balls} balls)."
            ),
        }

    def get_best_economy_bowler(self, season: Optional[int] = None, min_balls: int = 120) -> Dict[str, Any]:
        df = self.store.deliveries.copy()
        if season is not None:
            match_ids = set(self.store.matches[self.store.matches["season"] == season]["id"].tolist())
            df = df[df["match_id"].isin(match_ids)]
        grouped = df.groupby("bowler", as_index=False).agg(
            runs_conceded=("total_runs", "sum"),
            balls=("bowler", "count"),
        )
        grouped = grouped[grouped["balls"] >= min_balls].copy()
        if grouped.empty:
            return {"message": f"No bowler has at least {min_balls} balls in the selected data."}
        grouped["economy"] = grouped["runs_conceded"] * 6 / grouped["balls"]
        top = grouped.sort_values("economy", ascending=True).iloc[0]
        return {
            "season": season,
            "player": str(top["bowler"]),
            "economy": float(round(top["economy"], 2)),
            "balls": int(top["balls"]),
            "message": (
                f"Best economy: {top['bowler']} with economy {top['economy']:.2f} "
                f"(min {min_balls} balls)."
            ),
        }

    def season_winner(self, season: int) -> Dict[str, Any]:
        matches = self.store.matches
        season_matches = matches[matches["season"] == season]
        if season_matches.empty:
            return {"message": f"No match data found for IPL {season}."}

        winners = season_matches["winner"].dropna()
        winners = winners[winners.str.lower() != "unknown"]
        if winners.empty:
            return {"message": f"Winner data is not available for IPL {season}."}

        winner = winners.value_counts().idxmax()
        return {
            "season": season,
            "winner": winner,
            "message": f"IPL {season} winner: {winner}.",
        }

    def predict_winner(self, team1: str, team2: str) -> Dict[str, Any]:
        if self.prediction_model is None:
            return {"message": "Winner prediction model is not available due to limited data."}

        features = pd.DataFrame([{"team1": team1, "team2": team2}])
        pred = self.prediction_model.predict(features)[0]
        probs = self.prediction_model.predict_proba(features)[0]
        classes = self.prediction_model.named_steps["model"].classes_
        confidence = float(max(probs))
        return {
            "team1": team1,
            "team2": team2,
            "predicted_winner": str(pred),
            "confidence": confidence,
            "all_probabilities": {str(cls): float(prob) for cls, prob in zip(classes, probs)},
            "message": (
                f"Prediction: {pred} is more likely to win "
                f"(confidence: {confidence:.2%})."
            ),
        }

    def chat(self, query: str, session_id: str = "default") -> ChatbotResponse:
        last_context = self.session_context.get(session_id, {})
        parsed = parse_query(
            user_input=query,
            known_teams=self.store.teams,
            known_players=self.known_players,
            last_context=last_context,
        )

        intent = parsed.get("intent", "fallback")
        season = parsed.get("year")
        teams = parsed.get("teams", [])
        player = parsed.get("player")

        result: dict[str, Any] | None = None
        if intent == "top_batsman":
            result = self.get_top_batsman(season)
        elif intent == "top_bowler":
            result = self.get_top_bowler(season)
        elif intent == "top_six_hitter":
            result = self.get_top_six_hitter(season)
        elif intent == "top_four_hitter":
            result = self.get_top_four_hitter(season)
        elif intent == "best_strike_rate":
            result = self.get_best_strike_rate(season)
        elif intent == "best_economy":
            result = self.get_best_economy_bowler(season)
        elif intent == "season_winner" and season is not None:
            result = self.season_winner(season)
        elif intent in {"head_to_head", "prediction"} and len(teams) >= 2:
            if intent == "head_to_head":
                result = self.head_to_head(teams[0], teams[1])
            else:
                result = self.predict_winner(teams[0], teams[1])
        elif intent == "player_runs":
            if player:
                result = self.total_runs_by_player(player)
            else:
                result = {
                    "message": "Please mention the player name, for example: total runs by Virat Kohli."
                }

        # Update memory after parsing so follow-up turns can reuse intent/entities.
        self.session_context[session_id] = {
            "intent": intent,
            "year": season,
            "player": player,
            "team": parsed.get("team"),
            "teams": teams,
            "last_query": query,
        }

        if result is not None:
            payload = {**result, "parsed": parsed}
            return ChatbotResponse(text=result["message"], intent=intent, data=payload)

        fallback_text = (
            "I can help with IPL stats. Try questions like: "
            "'Who scored most runs in IPL 2019?', "
            "'Top bowler in 2020', "
            "'CSK vs RCB head to head', "
            "'Who won IPL in 2018?', "
            "'Who hit most sixes in IPL 2016?', "
            "or 'Predict winner between MI and CSK'."
        )
        return ChatbotResponse(text=fallback_text, intent="fallback", data={"parsed": parsed})

    def _extract_player_name(self, query: str) -> Optional[str]:
        pattern = r"(?:runs by|total runs(?: of| by)?|for)\s+([a-zA-Z\.\s]+)"
        match = re.search(pattern, query, flags=re.IGNORECASE)
        if not match:
            return None
        return " ".join(match.group(1).strip().split())

    def _train_winner_model(self) -> Optional[Pipeline]:
        matches = self.store.matches.copy()
        required_columns = {"team1", "team2", "winner"}
        if not required_columns.issubset(matches.columns):
            return None

        train_df = matches.dropna(subset=["team1", "team2", "winner"])
        if train_df["winner"].nunique() < 2 or len(train_df) < 10:
            return None

        X = train_df[["team1", "team2"]]
        y = train_df["winner"]

        preprocessor = ColumnTransformer(
            transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), ["team1", "team2"])],
            remainder="drop",
        )
        model = LogisticRegression(max_iter=300)

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )
        pipeline.fit(X, y)
        return pipeline

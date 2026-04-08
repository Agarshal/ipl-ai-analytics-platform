"""Streamlit frontend for IPL AI chatbot and analytics dashboard."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import pandas as pd
import requests
import seaborn as sns
import streamlit as st


st.set_page_config(page_title="IPL AI Chatbot", page_icon="🏏", layout="wide")
API_URL = os.getenv("IPL_API_URL", "http://127.0.0.1:8000/chat")


def _extract_year_from_season(season_value: object) -> int | None:
    text = str(season_value)
    if "/" in text and len(text) >= 7 and text[:4].isdigit() and text[-2:].isdigit():
        return (int(text[:4]) // 100) * 100 + int(text[-2:])
    if len(text) >= 4 and text[:4].isdigit():
        return int(text[:4])
    return None


@st.cache_data
def load_deliveries_data() -> pd.DataFrame:
    """Load deliveries-style data for charting from Kaggle or sample files."""
    unified_env = os.getenv("IPL_UNIFIED_CSV")
    deliveries_env = os.getenv("IPL_DELIVERIES_CSV")
    project_root = Path(__file__).resolve().parent.parent
    default_unified = project_root / "data" / "IPL.csv"
    default_deliveries = project_root / "data" / "deliveries.csv"

    if unified_env:
        data_path = Path(unified_env)
    elif deliveries_env:
        data_path = Path(deliveries_env)
    elif default_unified.exists():
        data_path = default_unified
    else:
        data_path = default_deliveries

    df = pd.read_csv(data_path, low_memory=False)

    rename_map = {}
    if "batter" in df.columns and "batsman" not in df.columns:
        rename_map["batter"] = "batsman"
    if "runs_batter" in df.columns and "batsman_runs" not in df.columns:
        rename_map["runs_batter"] = "batsman_runs"
    if "batsman_run" in df.columns and "batsman_runs" not in df.columns:
        rename_map["batsman_run"] = "batsman_runs"
    if "runs_total" in df.columns and "total_runs" not in df.columns:
        rename_map["runs_total"] = "total_runs"
    if "player_out" in df.columns and "player_dismissed" not in df.columns:
        rename_map["player_out"] = "player_dismissed"
    if rename_map:
        df = df.rename(columns=rename_map)

    if "batsman" not in df.columns or "batsman_runs" not in df.columns:
        raise ValueError(f"File '{data_path}' must include batsman and batsman_runs columns.")

    df["batsman_runs"] = pd.to_numeric(df["batsman_runs"], errors="coerce").fillna(0)
    if "total_runs" in df.columns:
        df["total_runs"] = pd.to_numeric(df["total_runs"], errors="coerce").fillna(0)
    else:
        df["total_runs"] = df["batsman_runs"]

    if "year" in df.columns:
        df["year"] = pd.to_numeric(df["year"], errors="coerce")
    elif "season" in df.columns:
        df["year"] = df["season"].apply(_extract_year_from_season)
    elif "date" in df.columns:
        df["year"] = pd.to_datetime(df["date"], errors="coerce").dt.year
    else:
        df["year"] = pd.NA

    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    return df


def call_chat_api(query: str) -> Dict[str, Any]:
    response = requests.post(API_URL, json={"query": query}, timeout=20)
    response.raise_for_status()
    return response.json()


def render_chat_tab() -> None:
    st.subheader("Chatbot")
    st.caption("Ask IPL questions about runs, wickets, head-to-head stats, winners, and predictions.")

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hi! Ask me things like:\n"
                    "- Who scored most runs in IPL 2019?\n"
                    "- Top bowler in 2020\n"
                    "- CSK vs RCB head to head\n"
                    "- Who won IPL in 2018?\n"
                    "- Predict winner between MI and CSK"
                ),
            }
        ]

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    with st.form("chat_form", clear_on_submit=True):
        query = st.text_input(
            "Ask your IPL question",
            placeholder="e.g. Who hit most sixes in IPL 2019?",
        )
        submit = st.form_submit_button("Ask")

    if submit and query.strip():
        user_query = query.strip()
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            try:
                payload = call_chat_api(user_query)
                answer = payload.get("response", "No response from server.")
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as exc:
                err = f"Could not connect to backend API ({API_URL}). Error: {exc}"
                st.error(err)
                st.session_state.messages.append({"role": "assistant", "content": err})


def render_analytics_tab(df: pd.DataFrame) -> None:
    st.subheader("Analytics Dashboard")
    years = sorted([int(y) for y in df["year"].dropna().unique()])
    if not years:
        st.warning("Year-wise analysis is unavailable because no year/season data was found.")
        return

    col1, col2 = st.columns(2)
    with col1:
        start_year = st.selectbox("From Year", years, index=0)
    with col2:
        end_year = st.selectbox("To Year", years, index=len(years) - 1)

    if start_year > end_year:
        st.error("From Year must be less than or equal to To Year.")
        return

    filtered = df[(df["year"] >= start_year) & (df["year"] <= end_year)].copy()
    if filtered.empty:
        st.info("No records found for this year range.")
        return

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Deliveries", f"{len(filtered):,}")
    metric2.metric("Runs Scored", f"{int(filtered['batsman_runs'].sum()):,}")
    metric3.metric("Players", f"{filtered['batsman'].nunique():,}")

    st.markdown("### Top Scorers")
    top_n = st.slider("Top N batters", min_value=5, max_value=30, value=10, step=1)
    top_batters = (
        filtered.groupby("batsman", as_index=False)["batsman_runs"]
        .sum()
        .sort_values("batsman_runs", ascending=False)
        .head(top_n)
    )
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    sns.barplot(data=top_batters, x="batsman_runs", y="batsman", ax=ax1, palette="viridis")
    ax1.set_title(f"Top {top_n} IPL Run Scorers ({start_year}-{end_year})")
    ax1.set_xlabel("Runs")
    ax1.set_ylabel("Batter")
    st.pyplot(fig1)
    st.download_button(
        "Download top scorers CSV",
        top_batters.to_csv(index=False).encode("utf-8"),
        file_name=f"top_scorers_{start_year}_{end_year}.csv",
        mime="text/csv",
    )

    st.markdown("### Top Wicket Takers")
    if "player_dismissed" in filtered.columns and "bowler" in filtered.columns:
        wickets = filtered[filtered["player_dismissed"].notna()]
        wickets = wickets[wickets["player_dismissed"].astype(str).str.lower() != "run out"]
        top_bowlers = (
            wickets.groupby("bowler", as_index=False)["player_dismissed"]
            .count()
            .rename(columns={"player_dismissed": "wickets"})
            .sort_values("wickets", ascending=False)
            .head(top_n)
        )
        fig2, ax2 = plt.subplots(figsize=(10, 5))
        sns.barplot(data=top_bowlers, x="wickets", y="bowler", ax=ax2, palette="mako")
        ax2.set_title(f"Top {top_n} Wicket Takers ({start_year}-{end_year})")
        ax2.set_xlabel("Wickets")
        ax2.set_ylabel("Bowler")
        st.pyplot(fig2)
        st.download_button(
            "Download top bowlers CSV",
            top_bowlers.to_csv(index=False).encode("utf-8"),
            file_name=f"top_bowlers_{start_year}_{end_year}.csv",
            mime="text/csv",
        )
    else:
        st.info("Bowling analysis unavailable: missing dismissal or bowler columns.")

    st.markdown("### Scorer Trends by Year")
    top_players_all = (
        filtered.groupby("batsman", as_index=False)["batsman_runs"]
        .sum()
        .sort_values("batsman_runs", ascending=False)
        .head(20)["batsman"]
        .tolist()
    )
    selected_players = st.multiselect(
        "Select players to compare yearly runs",
        options=top_players_all,
        default=top_players_all[:4],
    )
    if selected_players:
        trend_df = (
            filtered[filtered["batsman"].isin(selected_players)]
            .groupby(["year", "batsman"], as_index=False)["batsman_runs"]
            .sum()
        )
        fig3, ax3 = plt.subplots(figsize=(10, 5))
        sns.lineplot(data=trend_df, x="year", y="batsman_runs", hue="batsman", marker="o", ax=ax3)
        ax3.set_title("Year-wise Runs Comparison")
        ax3.set_xlabel("Year")
        ax3.set_ylabel("Runs")
        st.pyplot(fig3)
        st.download_button(
            "Download scorer trend CSV",
            trend_df.to_csv(index=False).encode("utf-8"),
            file_name=f"scorer_trend_{start_year}_{end_year}.csv",
            mime="text/csv",
        )

    st.markdown("### Bowler Comparison")
    if "bowler" in filtered.columns:
        bowler_options = (
            filtered.groupby("bowler")["total_runs"].count().sort_values(ascending=False).head(30).index.tolist()
        )
        selected_bowlers = st.multiselect(
            "Select bowlers to compare", options=bowler_options, default=bowler_options[:3]
        )
        if selected_bowlers:
            bowl_df = filtered[filtered["bowler"].isin(selected_bowlers)].copy()
            wicket_mask = bowl_df["player_dismissed"].notna() if "player_dismissed" in bowl_df.columns else False
            stats = (
                bowl_df.groupby("bowler", as_index=False)
                .agg(balls=("bowler", "count"), runs_conceded=("total_runs", "sum"))
            )
            if "player_dismissed" in bowl_df.columns:
                wickets_df = (
                    bowl_df[wicket_mask]
                    .groupby("bowler", as_index=False)["player_dismissed"]
                    .count()
                    .rename(columns={"player_dismissed": "wickets"})
                )
                stats = stats.merge(wickets_df, on="bowler", how="left")
            else:
                stats["wickets"] = 0
            stats["wickets"] = stats["wickets"].fillna(0).astype(int)
            stats["economy"] = (stats["runs_conceded"] * 6 / stats["balls"]).round(2)
            stats["strike_rate"] = (
                stats.apply(lambda r: round(r["balls"] / r["wickets"], 2) if r["wickets"] > 0 else None, axis=1)
            )
            st.dataframe(stats.sort_values("wickets", ascending=False), use_container_width=True)
            st.download_button(
                "Download bowler comparison CSV",
                stats.sort_values("wickets", ascending=False).to_csv(index=False).encode("utf-8"),
                file_name=f"bowler_comparison_{start_year}_{end_year}.csv",
                mime="text/csv",
            )

    st.markdown("### Head-to-Head Win Count")
    if {"batting_team", "bowling_team", "match_won_by", "match_id"}.issubset(filtered.columns):
        teams = sorted(
            set(filtered["batting_team"].dropna().unique()).union(
                set(filtered["bowling_team"].dropna().unique())
            )
        )
        if len(teams) >= 2:
            c1, c2 = st.columns(2)
            with c1:
                team_a = st.selectbox("Team A", teams, index=0)
            with c2:
                team_b = st.selectbox("Team B", teams, index=1 if len(teams) > 1 else 0)

            match_level = filtered.drop_duplicates(subset=["match_id"])[
                ["match_id", "batting_team", "bowling_team", "match_won_by"]
            ]
            h2h = match_level[
                ((match_level["batting_team"] == team_a) & (match_level["bowling_team"] == team_b))
                | ((match_level["batting_team"] == team_b) & (match_level["bowling_team"] == team_a))
            ]
            if not h2h.empty:
                wins = h2h["match_won_by"].value_counts().rename_axis("team").reset_index(name="wins")
                fig4, ax4 = plt.subplots(figsize=(8, 4))
                sns.barplot(data=wins, x="team", y="wins", ax=ax4, palette="crest")
                ax4.set_title(f"{team_a} vs {team_b} (Wins)")
                ax4.set_xlabel("Team")
                ax4.set_ylabel("Wins")
                plt.xticks(rotation=20)
                st.pyplot(fig4)
            else:
                st.info("No head-to-head matches in selected range.")

    st.markdown("### Venue Comparison")
    if {"venue", "match_id", "total_runs"}.issubset(filtered.columns):
        venue_stats = (
            filtered.groupby(["venue", "match_id"], as_index=False)["total_runs"]
            .sum()
            .groupby("venue", as_index=False)
            .agg(matches=("match_id", "nunique"), avg_1st_innings_runs=("total_runs", "mean"))
            .sort_values("avg_1st_innings_runs", ascending=False)
            .head(15)
        )
        fig5, ax5 = plt.subplots(figsize=(11, 5))
        sns.barplot(data=venue_stats, x="avg_1st_innings_runs", y="venue", ax=ax5, palette="flare")
        ax5.set_title("Top Venues by Average Runs per Innings")
        ax5.set_xlabel("Average Runs")
        ax5.set_ylabel("Venue")
        st.pyplot(fig5)
        st.download_button(
            "Download venue stats CSV",
            venue_stats.to_csv(index=False).encode("utf-8"),
            file_name=f"venue_stats_{start_year}_{end_year}.csv",
            mime="text/csv",
        )

    st.markdown("### Phase-wise Scoring (Powerplay / Middle / Death)")
    if "over" in filtered.columns:
        phase_df = filtered.copy()
        phase_df["over"] = pd.to_numeric(phase_df["over"], errors="coerce")
        phase_df = phase_df[phase_df["over"].notna()]
        phase_df["phase"] = phase_df["over"].apply(
            lambda x: "Powerplay (1-6)" if x <= 5 else ("Middle (7-15)" if x <= 14 else "Death (16-20)")
        )
        phase_stats = (
            phase_df.groupby("phase", as_index=False)["total_runs"]
            .sum()
            .sort_values("total_runs", ascending=False)
        )
        fig6, ax6 = plt.subplots(figsize=(8, 4))
        sns.barplot(data=phase_stats, x="phase", y="total_runs", ax=ax6, palette="Set2")
        ax6.set_title("Run Distribution by Match Phase")
        ax6.set_xlabel("Phase")
        ax6.set_ylabel("Runs")
        st.pyplot(fig6)
        st.download_button(
            "Download phase stats CSV",
            phase_stats.to_csv(index=False).encode("utf-8"),
            file_name=f"phase_stats_{start_year}_{end_year}.csv",
            mime="text/csv",
        )

    st.markdown("### Batter vs Bowler Matchup")
    if {"batsman", "bowler", "batsman_runs"}.issubset(filtered.columns):
        top_batters_for_matchup = (
            filtered.groupby("batsman")["batsman_runs"].sum().sort_values(ascending=False).head(20).index.tolist()
        )
        top_bowlers_for_matchup = (
            filtered.groupby("bowler")["total_runs"].count().sort_values(ascending=False).head(20).index.tolist()
        )
        c3, c4 = st.columns(2)
        with c3:
            sel_batter = st.selectbox("Select Batter", top_batters_for_matchup, index=0, key="matchup_batter")
        with c4:
            sel_bowler = st.selectbox("Select Bowler", top_bowlers_for_matchup, index=0, key="matchup_bowler")

        matchup = filtered[(filtered["batsman"] == sel_batter) & (filtered["bowler"] == sel_bowler)].copy()
        if matchup.empty:
            st.info("No deliveries found for this batter-bowler matchup in selected years.")
        else:
            balls = len(matchup)
            runs = int(matchup["batsman_runs"].sum())
            outs = 0
            if "player_dismissed" in matchup.columns:
                outs = int((matchup["player_dismissed"].fillna("").str.lower() == sel_batter.lower()).sum())
            strike_rate = round((runs / balls) * 100, 2) if balls > 0 else 0.0
            matchup_summary = pd.DataFrame(
                [
                    {
                        "batter": sel_batter,
                        "bowler": sel_bowler,
                        "balls": balls,
                        "runs": runs,
                        "dismissals": outs,
                        "strike_rate": strike_rate,
                    }
                ]
            )
            st.dataframe(matchup_summary, use_container_width=True)
            st.download_button(
                "Download matchup CSV",
                matchup_summary.to_csv(index=False).encode("utf-8"),
                file_name=f"matchup_{sel_batter}_vs_{sel_bowler}_{start_year}_{end_year}.csv".replace(" ", "_"),
                mime="text/csv",
            )

    st.markdown("### Batter vs Batter Comparison")
    if {"batsman", "batsman_runs"}.issubset(filtered.columns):
        top_batters_compare = (
            filtered.groupby("batsman")["batsman_runs"].sum().sort_values(ascending=False).head(30).index.tolist()
        )
        if len(top_batters_compare) >= 2:
            c5, c6 = st.columns(2)
            with c5:
                batter_a = st.selectbox(
                    "Batter A",
                    options=top_batters_compare,
                    index=0,
                    key="batter_compare_a",
                )
            with c6:
                default_idx = 1 if len(top_batters_compare) > 1 else 0
                batter_b = st.selectbox(
                    "Batter B",
                    options=top_batters_compare,
                    index=default_idx,
                    key="batter_compare_b",
                )

            compare_df = filtered[filtered["batsman"].isin([batter_a, batter_b])].copy()
            comparison_stats = (
                compare_df.groupby("batsman", as_index=False)
                .agg(
                    runs=("batsman_runs", "sum"),
                    balls=("batsman_runs", "count"),
                    fours=("batsman_runs", lambda s: int((s == 4).sum())),
                    sixes=("batsman_runs", lambda s: int((s == 6).sum())),
                )
            )
            comparison_stats["strike_rate"] = (comparison_stats["runs"] / comparison_stats["balls"] * 100).round(2)

            st.dataframe(comparison_stats, use_container_width=True)

            chart_df = comparison_stats.melt(
                id_vars=["batsman"],
                value_vars=["runs", "balls", "fours", "sixes", "strike_rate"],
                var_name="metric",
                value_name="value",
            )
            fig7, ax7 = plt.subplots(figsize=(10, 5))
            sns.barplot(data=chart_df, x="metric", y="value", hue="batsman", ax=ax7, palette="tab10")
            ax7.set_title(f"Batter Comparison: {batter_a} vs {batter_b}")
            ax7.set_xlabel("Metric")
            ax7.set_ylabel("Value")
            st.pyplot(fig7)

            st.download_button(
                "Download batter comparison CSV",
                comparison_stats.to_csv(index=False).encode("utf-8"),
                file_name=f"batter_comparison_{batter_a}_vs_{batter_b}_{start_year}_{end_year}.csv".replace(" ", "_"),
                mime="text/csv",
            )


st.title("🏏 IPL AI Chatbot + Analytics")
tab_chat, tab_viz = st.tabs(["Chatbot", "Visualizations"])

with tab_chat:
    render_chat_tab()

with tab_viz:
    try:
        deliveries_df = load_deliveries_data()
        render_analytics_tab(deliveries_df)
    except Exception as exc:
        st.warning(f"Visualization unavailable: {exc}")

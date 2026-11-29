import os
from datetime import datetime, timezone
import psycopg2
import requests

DB_CONFIG = {
    "dbname": os.getenv("PL_DB_NAME", "premier_league_ml"),
    "user": os.getenv("PL_DB_USER", "postgres"),
    "password": os.getenv("PL_DB_PASSWORD", ""),
    "host": os.getenv("PL_DB_HOST", "localhost"),
    "port": int(os.getenv("PL_DB_PORT", "5432")),
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Referer": "https://www.sofascore.com/",
    "Origin": "https://www.sofascore.com",
}


def fetch_json(url: str) -> dict:
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    return resp.json()


def parse_result(event: dict) -> str | None:
    status_type = event.get("status", {}).get("type")
    if status_type != "finished":
        return None
    winner = event.get("winnerCode")
    if winner == 1:
        return "H"
    if winner == 2:
        return "A"
    if winner == 3:
        return "D"
    home_g = event.get("homeScore", {}).get("current")
    away_g = event.get("awayScore", {}).get("current")
    if home_g is not None and away_g is not None:
        if home_g > away_g:
            return "H"
        if away_g > home_g:
            return "A"
        return "D"
    return None


def extract_all_period_stats(stats_json: dict) -> dict[str, tuple[float | None, float | None]]:
    """
    period == 'ALL' altindaki tum istatistikleri key -> (homeValue, awayValue) sozlugune cevirir.
    """
    result: dict[str, tuple[float | None, float | None]] = {}
    for period_block in stats_json.get("statistics", []):
        if period_block.get("period") != "ALL":
            continue
        for group in period_block.get("groups", []):
            for item in group.get("statisticsItems", []):
                key = item.get("key")
                if key:
                    result[key] = (item.get("homeValue"), item.get("awayValue"))
    return result


def compute_weighted_rating(players_data: list[dict]) -> float | None:
    weighted_sum = 0.0
    total_minutes = 0
    for entry in players_data:
        st = entry.get("statistics", {})
        minutes = st.get("minutesPlayed")
        rating = st.get("rating")
        if minutes and rating is not None and minutes > 0:
            weighted_sum += float(rating) * int(minutes)
            total_minutes += int(minutes)
    if total_minutes == 0:
        return None
    return round(weighted_sum / total_minutes, 2)


def ingest_match(match_id: int, event_data: dict | None = None, stats_data: dict | None = None, lineups_data: dict | None = None):
    if event_data is None:
        event_data = fetch_json(f"https://api.sofascore.com/api/v1/event/{match_id}").get("event", {})
    elif "event" in event_data:
        event_data = event_data["event"]

    if stats_data is None:
        stats_data = fetch_json(f"https://api.sofascore.com/api/v1/event/{match_id}/statistics")

    if lineups_data is None:
        lineups_data = fetch_json(f"https://api.sofascore.com/api/v1/event/{match_id}/lineups")

    season_name = event_data.get("season", {}).get("name", "unknown")
    matchweek = event_data.get("roundInfo", {}).get("round", 0)
    start_ts = event_data.get("startTimestamp")
    kickoff_utc = datetime.fromtimestamp(start_ts, tz=timezone.utc).replace(tzinfo=None) if start_ts else None

    home_team = event_data.get("homeTeam", {}).get("name", "Home")
    away_team = event_data.get("awayTeam", {}).get("name", "Away")
    status_type = event_data.get("status", {}).get("type", "scheduled")
    home_goals = event_data.get("homeScore", {}).get("current") if status_type == "finished" else None
    away_goals = event_data.get("awayScore", {}).get("current") if status_type == "finished" else None
    result_code = parse_result(event_data)

    all_stats = extract_all_period_stats(stats_data)

    def val(key: str, is_home: bool):
        pair = all_stats.get(key)
        if not pair:
            return None
        return pair[0] if is_home else pair[1]

    home_weighted_rating = compute_weighted_rating(lineups_data.get("home", {}).get("players", []))
    away_weighted_rating = compute_weighted_rating(lineups_data.get("away", {}).get("players", []))

    conn = psycopg2.connect(**DB_CONFIG)
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO matches (
                        match_id, season, matchweek, kickoff_utc,
                        home_team, away_team, home_goals, away_goals, result, status
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (match_id) DO UPDATE SET
                        season = EXCLUDED.season,
                        matchweek = EXCLUDED.matchweek,
                        kickoff_utc = EXCLUDED.kickoff_utc,
                        home_team = EXCLUDED.home_team,
                        away_team = EXCLUDED.away_team,
                        home_goals = EXCLUDED.home_goals,
                        away_goals = EXCLUDED.away_goals,
                        result = EXCLUDED.result,
                        status = EXCLUDED.status;
                    """,
                    (
                        match_id, season_name, matchweek, kickoff_utc,
                        home_team, away_team, home_goals, away_goals, result_code, status_type
                    ),
                )

                for is_home, team_name, w_rating in [
                    (True, home_team, home_weighted_rating),
                    (False, away_team, away_weighted_rating),
                ]:
                    cur.execute(
                        """
                        INSERT INTO team_match_stats (
                            match_id, team, is_home, xg, xgot, total_shots, shots_on_target,
                            big_chances, big_chances_missed, touches_in_box, possession,
                            final_third_entries, through_balls, tackles, interceptions,
                            recoveries, clearances, errors_leading_to_shot, goalkeeper_saves,
                            goals_prevented, yellow_cards, red_cards, weighted_player_rating
                        )
                        VALUES (
                            %s, %s, %s, %s, %s, %s, %s,
                            %s, %s, %s, %s,
                            %s, %s, %s, %s,
                            %s, %s, %s, %s,
                            %s, %s, %s, %s
                        )
                        ON CONFLICT (match_id, is_home) DO UPDATE SET
                            team = EXCLUDED.team,
                            xg = EXCLUDED.xg,
                            xgot = EXCLUDED.xgot,
                            total_shots = EXCLUDED.total_shots,
                            shots_on_target = EXCLUDED.shots_on_target,
                            big_chances = EXCLUDED.big_chances,
                            big_chances_missed = EXCLUDED.big_chances_missed,
                            touches_in_box = EXCLUDED.touches_in_box,
                            possession = EXCLUDED.possession,
                            final_third_entries = EXCLUDED.final_third_entries,
                            through_balls = EXCLUDED.through_balls,
                            tackles = EXCLUDED.tackles,
                            interceptions = EXCLUDED.interceptions,
                            recoveries = EXCLUDED.recoveries,
                            clearances = EXCLUDED.clearances,
                            errors_leading_to_shot = EXCLUDED.errors_leading_to_shot,
                            goalkeeper_saves = EXCLUDED.goalkeeper_saves,
                            goals_prevented = EXCLUDED.goals_prevented,
                            yellow_cards = EXCLUDED.yellow_cards,
                            red_cards = EXCLUDED.red_cards,
                            weighted_player_rating = EXCLUDED.weighted_player_rating;
                        """,
                        (
                            match_id, team_name, is_home,
                            val("expectedGoals", is_home),
                            val("expectedGoalsOnTarget", is_home),
                            val("totalShotsOnGoal", is_home),
                            val("shotsOnGoal", is_home),
                            val("bigChanceCreated", is_home),
                            val("bigChanceMissed", is_home),
                            val("touchesInOppBox", is_home),
                            val("ballPossession", is_home),
                            val("finalThirdEntries", is_home),
                            val("accurateThroughBall", is_home),
                            val("totalTackle", is_home),
                            val("interceptionWon", is_home),
                            val("ballRecovery", is_home),
                            val("totalClearance", is_home),
                            val("errorsLeadToShot", is_home),
                            val("goalkeeperSaves", is_home),
                            val("goalsPrevented", is_home),
                            val("yellowCards", is_home),
                            val("redCards", is_home),
                            w_rating,
                        ),
                    )

                for side_key, is_home, team_name in [
                    ("home", True, home_team),
                    ("away", False, away_team),
                ]:
                    for entry in lineups_data.get(side_key, {}).get("players", []):
                        p_info = entry.get("player", {})
                        st = entry.get("statistics", {})
                        player_id = p_info.get("id")
                        player_name = p_info.get("name")
                        if not player_id or not player_name:
                            continue
                        cur.execute(
                            """
                            INSERT INTO player_match_stats (
                                match_id, player_id, player_name, team, is_home, position,
                                minutes_played, rating, xg, xa, key_passes,
                                goals_prevented, recoveries, clearances
                            )
                            VALUES (
                                %s, %s, %s, %s, %s, %s,
                                %s, %s, %s, %s, %s,
                                %s, %s, %s
                            )
                            ON CONFLICT (match_id, player_id) DO UPDATE SET
                                player_name = EXCLUDED.player_name,
                                team = EXCLUDED.team,
                                is_home = EXCLUDED.is_home,
                                position = EXCLUDED.position,
                                minutes_played = EXCLUDED.minutes_played,
                                rating = EXCLUDED.rating,
                                xg = EXCLUDED.xg,
                                xa = EXCLUDED.xa,
                                key_passes = EXCLUDED.key_passes,
                                goals_prevented = EXCLUDED.goals_prevented,
                                recoveries = EXCLUDED.recoveries,
                                clearances = EXCLUDED.clearances;
                            """,
                            (
                                match_id,
                                player_id,
                                player_name,
                                team_name,
                                is_home,
                                entry.get("position") or p_info.get("position"),
                                st.get("minutesPlayed"),
                                st.get("rating"),
                                st.get("expectedGoals"),
                                st.get("expectedAssists"),
                                st.get("keyPass"),
                                st.get("goalsPrevented"),
                                st.get("ballRecovery"),
                                st.get("totalClearance"),
                            ),
                        )

        print(f"Basarili: match_id={match_id} ({home_team} vs {away_team}) veritabanina kaydedildi.")
    finally:
        conn.close()

import json
from datetime import datetime, timezone
from pathlib import Path
import psycopg2
import requests
from playwright.sync_api import sync_playwright

from ingest_match import (
    DB_CONFIG,
    HEADERS,
    compute_weighted_rating,
    extract_all_period_stats,
    parse_result,
)

TOURNAMENT_ID = 17
SEASONS = [
    (61627, "Premier League 24/25"),
    (76986, "Premier League 25/26"),
    (96668, "Premier League 26/27"),
]
CACHE_DIR = Path(__file__).resolve().parent / "cache"
TOURNAMENT_PAGE = f"https://www.sofascore.com/tournament/football/england/premier-league/{TOURNAMENT_ID}"
ROUND_API = f"https://www.sofascore.com/api/v1/unique-tournament/{TOURNAMENT_ID}/season/{{season_id}}/events/round"


def upsert_match_and_stats(cur, match_id: int, event_data: dict, stats_data: dict | None, lineups_data: dict | None):
    if "event" in event_data:
        event_data = event_data["event"]

    season_name = event_data.get("season", {}).get("name", "Premier League 26/27")
    matchweek = event_data.get("roundInfo", {}).get("round", 0)
    start_ts = event_data.get("startTimestamp")
    kickoff_utc = datetime.fromtimestamp(start_ts, tz=timezone.utc).replace(tzinfo=None) if start_ts else None

    home_team = event_data.get("homeTeam", {}).get("name", "Home")
    away_team = event_data.get("awayTeam", {}).get("name", "Away")
    status_type = event_data.get("status", {}).get("type", "scheduled")
    home_goals = event_data.get("homeScore", {}).get("current") if status_type == "finished" else None
    away_goals = event_data.get("awayScore", {}).get("current") if status_type == "finished" else None
    result_code = parse_result(event_data)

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

    if status_type != "finished" or stats_data is None or lineups_data is None:
        return

    all_stats = extract_all_period_stats(stats_data)

    def val(key: str, is_home: bool):
        pair = all_stats.get(key)
        if not pair:
            return None
        return pair[0] if is_home else pair[1]

    home_weighted_rating = compute_weighted_rating(lineups_data.get("home", {}).get("players", []))
    away_weighted_rating = compute_weighted_rating(lineups_data.get("away", {}).get("players", []))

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


class SofaScoreClient:
    """Fetch SofaScore API JSON directly, with a browser fallback for 403 responses."""

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self.playwright = None
        self.browser = None
        self.page = None

    def _start_browser(self):
        if self.page is not None:
            return
        print("SofaScore direct API access was blocked; opening a browser fallback.")
        self.playwright = sync_playwright().start()
        self.browser = self.playwright.chromium.launch(headless=False)
        context = self.browser.new_context(viewport={"width": 1366, "height": 768})
        self.page = context.new_page()
        self.page.goto(TOURNAMENT_PAGE, wait_until="domcontentloaded", timeout=30000)
        input("If SofaScore shows a verification page, complete it in the browser, then press Enter here...")

    def get_json(self, url):
        if self.page is None:
            try:
                response = self.session.get(url, timeout=25)
                response.raise_for_status()
                data = response.json()
                if isinstance(data, dict) and "error" not in data:
                    return data
                raise RuntimeError(f"SofaScore returned an API error for {url}.")
            except Exception as exc:
                print(f"Direct API request failed ({exc}).")
                self._start_browser()

        response = self.page.goto(url, wait_until="domcontentloaded", timeout=30000)
        if response is not None and response.status >= 400:
            raise RuntimeError(f"SofaScore API returned HTTP {response.status}: {url}")
        raw_text = self.page.locator("body").inner_text().strip()
        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"SofaScore did not return JSON for {url}.") from exc
        if not isinstance(data, dict) or "error" in data:
            raise RuntimeError(f"SofaScore returned an API error for {url}: {data}")
        return data

    def close(self):
        if self.browser is not None:
            self.browser.close()
        if self.playwright is not None:
            self.playwright.stop()
        self.session.close()


def _completed_data_ids(conn):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT match_id FROM team_match_stats GROUP BY match_id "
            "HAVING COUNT(DISTINCT is_home) = 2"
        )
        complete_team_stats = {row[0] for row in cur.fetchall()}
        cur.execute(
            "SELECT DISTINCT match_id FROM player_match_stats"
        )
        available_player_stats = {row[0] for row in cur.fetchall()}
    return complete_team_stats, available_player_stats


def _write_cache(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)


def main():
    conn = psycopg2.connect(**DB_CONFIG)
    client = SofaScoreClient()
    finished_count = 0
    scheduled_count = 0
    fixture_count = 0
    details_refreshed = 0
    details_missing = 0

    try:
        complete_team_stats, available_player_stats = _completed_data_ids(conn)
        for season_id, season_name in SEASONS:
            season_cache = CACHE_DIR / season_name.replace("Premier League ", "")
            season_fixtures = 0
            season_finished = 0
            print(f"\nSyncing {season_name} (SofaScore season {season_id})")
            for week in range(1, 39):
                round_url = f"{ROUND_API.format(season_id=season_id)}/{week}"
                round_data = client.get_json(round_url)
                events = round_data.get("events", [])
                _write_cache(season_cache / f"round_{week}.json", round_data)
                print(f"Matchweek {week:02d}: fetched {len(events)} fixtures.")

                for event in events:
                    match_id = event.get("id")
                    if not match_id:
                        continue

                    # The round response is the fresh source of truth. Never replace it
                    # with an older event_{id}.json cache entry.
                    event_payload = {"event": event}
                    _write_cache(season_cache / f"event_{match_id}.json", event_payload)
                    status_type = event.get("status", {}).get("type", "scheduled")
                    stats_data = None
                    lineups_data = None

                    if status_type == "finished":
                        finished_count += 1
                        season_finished += 1
                        needs_details = (
                            match_id not in complete_team_stats
                            or match_id not in available_player_stats
                        )
                        if needs_details:
                            try:
                                stats_data = client.get_json(
                                    f"https://www.sofascore.com/api/v1/event/{match_id}/statistics"
                                )
                                lineups_data = client.get_json(
                                    f"https://www.sofascore.com/api/v1/event/{match_id}/lineups"
                                )
                                _write_cache(season_cache / f"statistics_{match_id}.json", stats_data)
                                _write_cache(season_cache / f"lineups_{match_id}.json", lineups_data)
                                details_refreshed += 1
                            except Exception as exc:
                                details_missing += 1
                                print(f"  Match {match_id}: match details unavailable ({exc}).")
                    else:
                        scheduled_count += 1

                    with conn:
                        with conn.cursor() as cur:
                            upsert_match_and_stats(
                                cur, match_id, event_payload, stats_data, lineups_data
                            )
                    fixture_count += 1
                    season_fixtures += 1
                    if status_type == "finished" and stats_data is not None and lineups_data is not None:
                        complete_team_stats.add(match_id)
                        available_player_stats.add(match_id)
            print(
                f"{season_name}: {season_fixtures} fixtures, "
                f"{season_finished} finished."
            )

        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM matches WHERE status = 'finished';")
            db_finished = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM matches WHERE status != 'finished';")
            db_upcoming = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM team_match_stats;")
            db_team_rows = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM player_match_stats;")
            db_player_rows = cur.fetchone()[0]

        print(
            "\nSync complete: "
            f"{fixture_count} fixtures refreshed across {len(SEASONS)} seasons; "
            f"{finished_count} finished, {scheduled_count} scheduled/postponed; "
            f"match details fetched for {details_refreshed} fixtures"
            + (f" ({details_missing} could not be fetched)" if details_missing else ".")
        )
        print(
            f"Database totals -> finished matches: {db_finished}, "
            f"not finished: {db_upcoming}, team stat rows: {db_team_rows}, "
            f"player stat rows: {db_player_rows}"
        )
    finally:
        client.close()
        conn.close()


if __name__ == "__main__":
    main()

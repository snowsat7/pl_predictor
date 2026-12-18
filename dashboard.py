"""Local web dashboard for Premier League prediction results."""

import json
import hashlib
import math
from collections import OrderedDict
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import accuracy_score, log_loss, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import pipeline


ROOT = Path(__file__).resolve().parent
LABEL_NAMES = {"H": "Home win", "D": "Draw", "A": "Away win"}
BASE_ENSEMBLE_WEIGHTS = {"poisson": 0.4, "logistic": 0.3, "histGradientBoosting": 0.3}
_PAYLOAD_CACHE = OrderedDict()
_PAYLOAD_CACHE_LOCK = Lock()
_PAYLOAD_CACHE_LIMIT = 16
MODEL_CACHE_VERSION = "53-features-fixed-ensemble-v1"


def _data_fingerprint(*frames):
    digest = hashlib.blake2b(digest_size=16)
    for frame in frames:
        stable_frame = frame.sort_values(
            list(frame.columns), kind="mergesort", na_position="last"
        ).reset_index(drop=True)
        digest.update("|".join(map(str, frame.columns)).encode("utf-8"))
        digest.update(pd.util.hash_pandas_object(stable_frame, index=False).values.tobytes())
    return digest.hexdigest()


def _forecast_fingerprint(matches, team_stats, player_stats, season, week):
    week_numbers = pd.to_numeric(matches["matchweek"], errors="coerce")
    target_mask = (matches["season"].astype(str) == str(season)) & (week_numbers == int(week))
    kickoff = pd.to_datetime(matches["kickoff_utc"], utc=True, errors="coerce")
    target_kickoff = kickoff[target_mask].min()
    if pd.notna(target_kickoff):
        relevant = kickoff.lt(target_kickoff) | target_mask
    else:
        relevant = (
            (matches["season"].astype(str) == str(season))
            & (week_numbers <= int(week))
        )
    relevant_ids = set(matches.loc[relevant, "match_id"])
    relevant_matches = matches.loc[relevant].copy()
    relevant_team_stats = team_stats[team_stats["match_id"].isin(relevant_ids)].copy()
    relevant_player_stats = player_stats[player_stats["match_id"].isin(relevant_ids)].copy()
    return _data_fingerprint(relevant_matches, relevant_team_stats, relevant_player_stats)


def _class_probability(probabilities, classes, label):
    return float(probabilities[classes.index(label)]) if label in classes else 0.0


def _stat_number(stats, column, digits=1):
    if stats.empty or column not in stats.columns:
        return None
    value = pd.to_numeric(stats.iloc[0][column], errors="coerce")
    return round(float(value), digits) if pd.notna(value) else None


def _poisson_score_probability(home_rate, away_rate, scoreline, max_goals=5):
    home_goals, away_goals = (int(value) for value in scoreline.split("-"))
    home_rate = float(np.clip(home_rate, 0.05, 6.0))
    away_rate = float(np.clip(away_rate, 0.05, 6.0))
    home_pmf = np.array([
        np.exp(-home_rate) * home_rate ** goals / math.factorial(goals)
        for goals in range(max_goals + 1)
    ])
    away_pmf = np.array([
        np.exp(-away_rate) * away_rate ** goals / math.factorial(goals)
        for goals in range(max_goals + 1)
    ])
    home_pmf /= home_pmf.sum()
    away_pmf /= away_pmf.sum()
    return float(home_pmf[home_goals] * away_pmf[away_goals])


def _row_number(row, column, digits=2):
    value = pd.to_numeric(row.get(column), errors="coerce")
    return round(float(value), digits) if pd.notna(value) else None


def _fit_components(train, evaluation, feature_cols, sample_weight=None):
    poisson_fit = {"reg__sample_weight": sample_weight} if sample_weight is not None else {}
    logistic_fit = {"clf__sample_weight": sample_weight} if sample_weight is not None else {}
    gradient_fit = {"sample_weight": sample_weight} if sample_weight is not None else {}
    poisson_home = Pipeline([
        ("scaler", StandardScaler()),
        ("reg", PoissonRegressor(alpha=0.25, max_iter=1000)),
    ]).fit(train[feature_cols], train["home_goals"], **poisson_fit)
    poisson_away = Pipeline([
        ("scaler", StandardScaler()),
        ("reg", PoissonRegressor(alpha=0.25, max_iter=1000)),
    ]).fit(train[feature_cols], train["away_goals"], **poisson_fit)
    goals_home = poisson_home.predict(evaluation[feature_cols])
    goals_away = poisson_away.predict(evaluation[feature_cols])

    logistic = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.5, max_iter=1000)),
    ]).fit(train[feature_cols], train["target_1x2"], **logistic_fit)
    gradient = HistGradientBoostingClassifier(
        max_iter=80,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=8,
        random_state=42,
    ).fit(train[feature_cols], train["target_1x2"], **gradient_fit)
    logistic_raw = logistic.predict_proba(evaluation[feature_cols])
    gradient_raw = gradient.predict_proba(evaluation[feature_cols])
    logistic_classes = list(logistic.classes_)
    gradient_classes = list(gradient.classes_)

    poisson_probs = np.asarray([
        pipeline.poisson_score_and_1x2(home, away)[1]
        for home, away in zip(goals_home, goals_away)
    ])
    logistic_probs = np.asarray([
        [_class_probability(row, logistic_classes, label) for label in ("H", "D", "A")]
        for row in logistic_raw
    ])
    gradient_probs = np.asarray([
        [_class_probability(row, gradient_classes, label) for label in ("H", "D", "A")]
        for row in gradient_raw
    ])
    return {
        "goalsHome": goals_home,
        "goalsAway": goals_away,
        "poisson": poisson_probs,
        "logistic": logistic_probs,
        "histGradientBoosting": gradient_probs,
    }


def _season_sample_weights(train, target_season, evaluation):
    """Weight the current season most, while retaining older seasons as data."""
    if "season" not in train.columns:
        return None
    dated = pd.concat([train, evaluation], ignore_index=True)
    season_order = dated.assign(
        _kickoff=pd.to_datetime(dated["kickoff_utc"], utc=True, errors="coerce")
    ).groupby("season")["_kickoff"].min().sort_values()
    ranks = {season: rank for rank, season in enumerate(season_order.index)}
    target_rank = ranks.get(target_season, len(ranks) - 1)
    if target_rank == 0:
        return None
    return np.asarray([
        0.5 ** max(0, target_rank - ranks.get(season, target_rank))
        for season in train["season"]
    ], dtype=float)


def dashboard_payload(week=None, force_refresh=False):
    engine = pipeline.get_engine()
    try:
        matches, team_stats, player_stats = pipeline.load_data(engine, max_matchweek=38)
    finally:
        engine.dispose()

    if matches.empty:
        raise ValueError("No matches were found in the database.")

    matches["matchweek"] = pd.to_numeric(matches["matchweek"], errors="coerce")
    active_season = pipeline.latest_season(matches)
    season_matches = matches[matches["season"].astype(str) == str(active_season)].copy()
    active_week = pipeline.next_incomplete_matchweek(season_matches)
    played = matches["home_goals"].notna() & matches["away_goals"].notna()
    completed_weeks = sorted(
        int(value) for value in season_matches.loc[
            season_matches["home_goals"].notna() & season_matches["away_goals"].notna(), "matchweek"
        ].dropna().unique()
    )
    if active_week is None and not completed_weeks:
        raise ValueError("The season is complete; there are no upcoming fixtures to predict.")
    available_weeks = [value for value in completed_weeks if active_week is None or value <= active_week]
    if active_week is not None and active_week not in available_weeks:
        available_weeks.append(active_week)
    available_weeks = sorted(set(available_weeks))
    if week is None or int(week) == 0:
        week = active_week if active_week is not None else completed_weeks[-1]
    else:
        week = int(week)
        if week not in available_weeks:
            raise ValueError(f"Matchweek {week} is not available. Choose a completed matchweek or the active one.")

    data_version = (
        f"{MODEL_CACHE_VERSION}-{active_season}-"
        f"{_forecast_fingerprint(matches, team_stats, player_stats, active_season, week)}"
    )
    cache_key = (data_version, int(week))
    disk_cache_token = hashlib.blake2b(data_version.encode("utf-8"), digest_size=16).hexdigest()
    disk_cache_path = ROOT / "cache" / "dashboard_payloads" / f"{MODEL_CACHE_VERSION}_{disk_cache_token}_mw{int(week):02d}.json"
    if not force_refresh:
        with _PAYLOAD_CACHE_LOCK:
            cached_payload = _PAYLOAD_CACHE.get(cache_key)
            if cached_payload is not None:
                _PAYLOAD_CACHE.move_to_end(cache_key)
                cached_payload["activeWeek"] = active_week
                cached_payload["isActiveWeek"] = week == active_week
                cached_payload["availableWeeks"] = available_weeks
                return cached_payload
        try:
            with disk_cache_path.open("r", encoding="utf-8") as cache_file:
                cached_payload = json.load(cache_file)
            with _PAYLOAD_CACHE_LOCK:
                _PAYLOAD_CACHE[cache_key] = cached_payload
                _PAYLOAD_CACHE.move_to_end(cache_key)
            cached_payload["activeWeek"] = active_week
            cached_payload["isActiveWeek"] = week == active_week
            cached_payload["availableWeeks"] = available_weeks
            return cached_payload
        except (OSError, json.JSONDecodeError):
            pass

    data, feature_cols = pipeline.build_features(
        matches, team_stats, player_stats,
        training_cutoff_week=week - 1, target_season=active_season,
    )
    train = data.loc[pipeline.training_mask(data, active_season, week)].copy()
    test = data[
        (data["season"].astype(str) == str(active_season))
        & (data["matchweek"] == week)
    ].copy()
    if train.empty or test.empty:
        raise ValueError("There is not enough completed match data to forecast this matchweek.")

    ensemble_weights = dict(BASE_ENSEMBLE_WEIGHTS)
    weight_learning = {
        "validationRounds": [],
        "losses": None,
        "method": "Fixed 40/30/30 weights; adaptive weights were not retained after backtesting",
    }
    component_predictions = _fit_components(
        train, test, feature_cols, _season_sample_weights(train, active_season, test)
    )
    goals_home = component_predictions["goalsHome"]
    goals_away = component_predictions["goalsAway"]

    rows = []
    truth = []
    predicted = []
    blended_adh = []
    scored_positions = []
    component_probability_rows = {name: [] for name in ("poisson", "logistic", "histGradientBoosting", "ensemble")}
    for pos, (_, row) in enumerate(test.iterrows()):
        score, _ = pipeline.poisson_score_and_1x2(goals_home[pos], goals_away[pos])
        poisson_probs = dict(zip(("H", "D", "A"), component_predictions["poisson"][pos]))
        logistic_match_probs = {
            label: float(component_predictions["logistic"][pos, index])
            for index, label in enumerate(("H", "D", "A"))
        }
        gradient_match_probs = {
            label: float(component_predictions["histGradientBoosting"][pos, index])
            for index, label in enumerate(("H", "D", "A"))
        }
        probs = {
            label: (
                ensemble_weights["poisson"] * poisson_probs[label]
                + ensemble_weights["logistic"] * logistic_match_probs[label]
                + ensemble_weights["histGradientBoosting"] * gradient_match_probs[label]
            )
            for label in ("H", "D", "A")
        }

        predicted_label = max(("H", "D", "A"), key=lambda label: probs[label])
        is_played = bool(row["is_played"])
        actual_label = str(row["target_1x2"]) if is_played else None
        if is_played:
            truth.append(actual_label)
            predicted.append(predicted_label)
            blended_adh.append([probs["A"], probs["D"], probs["H"]])
            scored_positions.append(pos)
            for name, component in (
                ("poisson", poisson_probs),
                ("logistic", logistic_match_probs),
                ("histGradientBoosting", gradient_match_probs),
                ("ensemble", probs),
            ):
                component_probability_rows[name].append(
                    [component["A"], component["D"], component["H"]]
                )

        fixture_stats = team_stats[team_stats["match_id"] == row["match_id"]]
        home_stats = fixture_stats[fixture_stats["is_home"] == True]
        away_stats = fixture_stats[fixture_stats["is_home"] == False]

        def basic_stats(side_stats):
            return {
                "xg": _stat_number(side_stats, "xg", 2),
                "xgot": _stat_number(side_stats, "xgot", 2),
                "shots": _stat_number(side_stats, "total_shots", 0),
                "shotsOnTarget": _stat_number(side_stats, "shots_on_target", 0),
                "bigChances": _stat_number(side_stats, "big_chances", 0),
                "possession": _stat_number(side_stats, "possession", 1),
                "finalThirdEntries": _stat_number(side_stats, "final_third_entries", 0),
                "tackles": _stat_number(side_stats, "tackles", 0),
                "saves": _stat_number(side_stats, "goalkeeper_saves", 0),
            }

        kickoff = row["kickoff_utc"]
        if pd.notna(kickoff):
            kickoff = pd.to_datetime(kickoff, utc=True).isoformat()
        else:
            kickoff = None
        rows.append({
            "matchId": int(row["match_id"]),
            "kickoff": kickoff,
            "homeTeam": str(row["home_team"]),
            "awayTeam": str(row["away_team"]),
            "homeGoals": int(row["home_goals"]) if is_played else None,
            "awayGoals": int(row["away_goals"]) if is_played else None,
            "actualResult": actual_label,
            "predictedResult": predicted_label,
            "predictedResultName": LABEL_NAMES[predicted_label],
            "isPlayed": is_played,
            "correct": actual_label == predicted_label if is_played else None,
            "scoreline": score,
            "scorelineProbability": round(
                _poisson_score_probability(goals_home[pos], goals_away[pos], score), 4
            ),
            "expectedHomeGoals": round(float(goals_home[pos]), 2),
            "expectedAwayGoals": round(float(goals_away[pos]), 2),
            "modelProbabilities": {
                "poisson": {"home": float(poisson_probs["H"]), "draw": float(poisson_probs["D"]), "away": float(poisson_probs["A"])},
                "logistic": {"home": logistic_match_probs["H"], "draw": logistic_match_probs["D"], "away": logistic_match_probs["A"]},
                "histGradientBoosting": {"home": gradient_match_probs["H"], "draw": gradient_match_probs["D"], "away": gradient_match_probs["A"]},
                "ensemble": {"home": float(probs["H"]), "draw": float(probs["D"]), "away": float(probs["A"])},
            },
            "ensembleWeights": ensemble_weights,
            "featureInputs": {
                "homeXg": _row_number(row, "home_xg_exp"),
                "awayXg": _row_number(row, "away_xg_exp"),
                "homeXga": _row_number(row, "home_xga_exp"),
                "awayXga": _row_number(row, "away_xga_exp"),
                "homeXgot": _row_number(row, "home_xgot_exp"),
                "awayXgot": _row_number(row, "away_xgot_exp"),
                "homeXgotAllowed": _row_number(row, "home_xgot_allowed_exp"),
                "awayXgotAllowed": _row_number(row, "away_xgot_allowed_exp"),
                "homeGkPrevented": _row_number(row, "home_goals_prevented_exp"),
                "awayGkPrevented": _row_number(row, "away_goals_prevented_exp"),
                "homeMatchupXg": _row_number(row, "home_matchup_xg"),
                "awayMatchupXg": _row_number(row, "away_matchup_xg"),
                "matchupXgEdge": _row_number(row, "diff_matchup_xg"),
            },
            "homeStats": basic_stats(home_stats),
            "awayStats": basic_stats(away_stats),
            "probabilities": {
                "home": round(probs["H"], 4),
                "draw": round(probs["D"], 4),
                "away": round(probs["A"], 4),
            },
        })

    top_confidences = [max(row["probabilities"].values()) for row in rows]
    scored = test.iloc[scored_positions]
    accuracy = float(accuracy_score(truth, predicted)) if truth else None
    logloss = float(log_loss(truth, blended_adh, labels=["A", "D", "H"])) if truth else None
    goal_mae_home = float(mean_absolute_error(scored["home_goals"], goals_home[scored_positions])) if truth else None
    goal_mae_away = float(mean_absolute_error(scored["away_goals"], goals_away[scored_positions])) if truth else None
    model_metrics = {}
    if truth:
        for name, probability_rows in component_probability_rows.items():
            class_probabilities = np.asarray(probability_rows)
            model_prediction = np.asarray(["A", "D", "H"])[class_probabilities.argmax(axis=1)]
            model_metrics[name] = {
                "accuracy": float(accuracy_score(truth, model_prediction)),
                "logLoss": float(log_loss(truth, class_probabilities, labels=["A", "D", "H"])),
            }
    else:
        model_metrics = {name: None for name in component_probability_rows}
    summary = {
        "matches": len(rows),
        "scoredMatches": len(scored_positions),
        "correct": sum(row["correct"] is True for row in rows),
        "accuracy": accuracy,
        "logLoss": logloss,
        "goalMaeHome": goal_mae_home,
        "goalMaeAway": goal_mae_away,
        "avgConfidence": float(np.mean(top_confidences)),
        "featureCount": len(feature_cols),
        "trainingMatches": len(train),
        "modelMetrics": model_metrics,
        "ensembleWeights": ensemble_weights,
        "weightLearning": weight_learning,
    }
    payload = {
        "week": week,
        "activeWeek": active_week,
        "isActiveWeek": week == active_week,
        "season": active_season or "Premier League",
        "availableWeeks": available_weeks,
        "summary": summary,
        "matches": rows,
    }
    with _PAYLOAD_CACHE_LOCK:
        _PAYLOAD_CACHE[cache_key] = payload
        _PAYLOAD_CACHE.move_to_end(cache_key)
        while len(_PAYLOAD_CACHE) > _PAYLOAD_CACHE_LIMIT:
            _PAYLOAD_CACHE.popitem(last=False)
    try:
        disk_cache_path.parent.mkdir(parents=True, exist_ok=True)
        disk_cache_path.write_text(
            json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
    except OSError as exc:
        print(f"[dashboard] Could not persist prediction cache: {exc}")
    return payload


class DashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/dashboard":
            if parsed.path == "/":
                self.path = "/index.html"
            return super().do_GET()

        try:
            query = parse_qs(parsed.query)
            week = int(query.get("week", ["0"])[0])
            force_refresh = query.get("refresh", ["0"])[0] == "1"
            payload = dashboard_payload(week, force_refresh=force_refresh)
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(200)
        except Exception as exc:
            body = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
            self.send_response(500)

        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        # Serve the latest local UI immediately after a code edit/restart.
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        super().end_headers()

    def log_message(self, format, *args):
        print(f"[dashboard] {format % args}")


def main():
    host, port = "127.0.0.1", 8000
    try:
        server = ThreadingHTTPServer((host, port), DashboardHandler)
    except OSError as exc:
        print(f"Could not start dashboard on {host}:{port}: {exc}")
        print("Port 8000 may already be serving another dashboard process.")
        return
    print(f"Dashboard source: {ROOT}")
    print(f"Premier League dashboard: http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

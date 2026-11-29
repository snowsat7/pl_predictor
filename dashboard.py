"""Local web dashboard for Premier League prediction results."""

import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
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


def _class_probability(probabilities, classes, label):
    return float(probabilities[classes.index(label)]) if label in classes else 0.0


def _stat_number(stats, column, digits=1):
    if stats.empty or column not in stats.columns:
        return None
    value = pd.to_numeric(stats.iloc[0][column], errors="coerce")
    return round(float(value), digits) if pd.notna(value) else None


def dashboard_payload(week):
    engine = pipeline.get_engine()
    try:
        matches, team_stats, player_stats = pipeline.load_data(engine, max_matchweek=38)
    finally:
        engine.dispose()

    if matches.empty:
        raise ValueError("No matches were found in the database.")

    matches["matchweek"] = pd.to_numeric(matches["matchweek"], errors="coerce")
    played_weeks = sorted(
        int(value)
        for value in matches.loc[
            matches["home_goals"].notna() & matches["away_goals"].notna(), "matchweek"
        ].dropna().unique()
        if int(value) >= 2
    )
    if week not in played_weeks:
        raise ValueError(f"Matchweek {week} has no completed fixtures to evaluate yet.")

    data, feature_cols = pipeline.build_features(
        matches, team_stats, player_stats, training_cutoff_week=week - 1
    )
    train = data[(data["matchweek"] < week) & data["is_played"]].copy()
    test = data[(data["matchweek"] == week) & data["is_played"]].copy()
    if train.empty or test.empty:
        raise ValueError("There is not enough completed match data for this week.")

    poisson_home = Pipeline([
        ("scaler", StandardScaler()),
        ("reg", PoissonRegressor(alpha=0.25, max_iter=1000)),
    ])
    poisson_away = Pipeline([
        ("scaler", StandardScaler()),
        ("reg", PoissonRegressor(alpha=0.25, max_iter=1000)),
    ])
    poisson_home.fit(train[feature_cols], train["home_goals"])
    poisson_away.fit(train[feature_cols], train["away_goals"])
    goals_home = poisson_home.predict(test[feature_cols])
    goals_away = poisson_away.predict(test[feature_cols])

    logistic = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.5, max_iter=1000)),
    ])
    gradient = HistGradientBoostingClassifier(
        max_iter=80,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=8,
        random_state=42,
    )
    logistic.fit(train[feature_cols], train["target_1x2"])
    gradient.fit(train[feature_cols], train["target_1x2"])
    logistic_probs = logistic.predict_proba(test[feature_cols])
    gradient_probs = gradient.predict_proba(test[feature_cols])
    logistic_classes = list(logistic.classes_)
    gradient_classes = list(gradient.classes_)

    rows = []
    truth = []
    predicted = []
    blended_adh = []
    for pos, (_, row) in enumerate(test.iterrows()):
        score, poisson_1x2 = pipeline.poisson_score_and_1x2(
            goals_home[pos], goals_away[pos]
        )
        probs = {}
        for label, poisson_probability in zip(("H", "D", "A"), poisson_1x2):
            lr_probability = _class_probability(
                logistic_probs[pos], logistic_classes, label
            )
            hgb_probability = _class_probability(
                gradient_probs[pos], gradient_classes, label
            )
            probs[label] = (
                0.4 * poisson_probability + 0.3 * lr_probability + 0.3 * hgb_probability
            )

        predicted_label = max(("H", "D", "A"), key=lambda label: probs[label])
        actual_label = str(row["target_1x2"])
        truth.append(actual_label)
        predicted.append(predicted_label)
        blended_adh.append([probs["A"], probs["D"], probs["H"]])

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
            "homeGoals": int(row["home_goals"]),
            "awayGoals": int(row["away_goals"]),
            "actualResult": actual_label,
            "predictedResult": predicted_label,
            "predictedResultName": LABEL_NAMES[predicted_label],
            "correct": actual_label == predicted_label,
            "scoreline": score,
            "expectedHomeGoals": round(float(goals_home[pos]), 2),
            "expectedAwayGoals": round(float(goals_away[pos]), 2),
            "homeStats": basic_stats(home_stats),
            "awayStats": basic_stats(away_stats),
            "probabilities": {
                "home": round(probs["H"], 4),
                "draw": round(probs["D"], 4),
                "away": round(probs["A"], 4),
            },
        })

    top_confidences = [max(row["probabilities"].values()) for row in rows]
    summary = {
        "matches": len(rows),
        "correct": sum(row["correct"] for row in rows),
        "accuracy": float(accuracy_score(truth, predicted)),
        "logLoss": float(log_loss(truth, blended_adh, labels=["A", "D", "H"])),
        "goalMaeHome": float(mean_absolute_error(test["home_goals"], goals_home)),
        "goalMaeAway": float(mean_absolute_error(test["away_goals"], goals_away)),
        "avgConfidence": float(np.mean(top_confidences)),
        "featureCount": len(feature_cols),
        "trainingMatches": len(train),
    }
    return {
        "week": week,
        "season": str(matches["season"].dropna().iloc[0]) if matches["season"].notna().any() else "Premier League",
        "availableWeeks": played_weeks,
        "summary": summary,
        "matches": rows,
    }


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
            if week == 0:
                engine = pipeline.get_engine()
                try:
                    all_matches, _, _ = pipeline.load_data(engine, max_matchweek=38)
                finally:
                    engine.dispose()
                played = all_matches.loc[
                    all_matches["home_goals"].notna() & all_matches["away_goals"].notna(), "matchweek"
                ]
                if played.empty:
                    raise ValueError("No completed matchweeks are available yet.")
                week = int(pd.to_numeric(played, errors="coerce").max())
            if week < 2 or week > 38:
                raise ValueError("Choose a matchweek from 2 to 38.")
            payload = dashboard_payload(week)
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(200)
        except Exception as exc:
            body = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
            self.send_response(500)

        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        print(f"[dashboard] {format % args}")


def main():
    host, port = "127.0.0.1", 8000
    server = ThreadingHTTPServer((host, port), DashboardHandler)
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

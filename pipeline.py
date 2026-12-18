import math
import os
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss, mean_absolute_error


DB_CONFIG = {
    "dbname": os.getenv("PL_DB_NAME", "premier_league_ml"),
    "user": os.getenv("PL_DB_USER", "postgres"),
    "password": os.getenv("PL_DB_PASSWORD", ""),
    "host": os.getenv("PL_DB_HOST", "localhost"),
    "port": int(os.getenv("PL_DB_PORT", "5432")),
}


def get_engine():
    url = (
        f"postgresql+psycopg2://{DB_CONFIG['user']}:{DB_CONFIG['password']}"
        f"@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['dbname']}"
    )
    return create_engine(url)


def load_data(engine, max_matchweek=38):
    matches = pd.read_sql(
        text("""
        SELECT match_id, season, matchweek, kickoff_utc,
               home_team, away_team, home_goals, away_goals, result, status
        FROM matches
        WHERE matchweek <= :max_matchweek
        ORDER BY matchweek, kickoff_utc, match_id
        """),
        engine,
        params={"max_matchweek": max_matchweek},
    )
    team_stats = pd.read_sql(
        """
        SELECT match_id, team, is_home, xg, xgot, total_shots, shots_on_target,
               big_chances, big_chances_missed, touches_in_box, possession,
               final_third_entries, through_balls, tackles, interceptions,
               recoveries, clearances, errors_leading_to_shot, goalkeeper_saves,
               goals_prevented, yellow_cards, red_cards, weighted_player_rating
        FROM team_match_stats
        """,
        engine,
    )
    player_stats = pd.read_sql(
        """
        SELECT match_id, team, minutes_played, rating, xg, xa, key_passes, goals_prevented
        FROM player_match_stats
        """,
        engine,
    )
    return matches, team_stats, player_stats


def latest_season(matches):
    """Return the season with the latest scheduled kickoff in the database."""
    if matches.empty:
        return None
    dates = matches.assign(
        _kickoff=pd.to_datetime(matches["kickoff_utc"], utc=True, errors="coerce")
    ).groupby("season")["_kickoff"].max().dropna()
    return str(dates.idxmax()) if not dates.empty else str(matches["season"].dropna().iloc[-1])


def training_mask(matches, target_season, target_week):
    """Played rows kicked off before the first fixture of a target round."""
    weeks = pd.to_numeric(matches["matchweek"], errors="coerce")
    target_rows = matches[(matches["season"].astype(str) == str(target_season)) & (weeks == int(target_week))]
    kickoff = pd.to_datetime(matches["kickoff_utc"], utc=True, errors="coerce")
    target_kickoff = pd.to_datetime(target_rows["kickoff_utc"], utc=True, errors="coerce").min()
    played = matches["home_goals"].notna() & matches["away_goals"].notna()
    if pd.notna(target_kickoff):
        return played & kickoff.lt(target_kickoff)

    # Fallback for incomplete fixture metadata: include earlier seasons and
    # earlier rounds in the requested season.
    season_start = matches.assign(_kickoff=kickoff).groupby("season")["_kickoff"].min()
    target_start = season_start.get(target_season)
    earlier_seasons = matches["season"].map(season_start).lt(target_start)
    same_season_prior = (matches["season"].astype(str) == str(target_season)) & (weeks < int(target_week))
    return played & (earlier_seasons | same_season_prior)


def build_features(
    matches: pd.DataFrame,
    team_stats: pd.DataFrame,
    player_stats: pd.DataFrame,
    training_cutoff_week=10,
    target_season=None,
):
    df_m = matches.copy()
    if target_season is None:
        target_season = latest_season(df_m)
    df_m["kickoff_utc"] = pd.to_datetime(df_m["kickoff_utc"], utc=True, errors="coerce")
    df_m["is_played"] = df_m["home_goals"].notna() & df_m["away_goals"].notna()

    actual_h_xg = (
        team_stats[team_stats["is_home"] == True][["match_id", "xg"]]
        .rename(columns={"xg": "actual_home_xg"})
    )
    actual_a_xg = (
        team_stats[team_stats["is_home"] == False][["match_id", "xg"]]
        .rename(columns={"xg": "actual_away_xg"})
    )
    df_m = df_m.merge(actual_h_xg, on="match_id", how="left").merge(actual_a_xg, on="match_id", how="left")

    # Build one row per fixture side first, then attach match stats when they exist.
    # This keeps scheduled fixtures in the feature table even though they have no
    # team_match_stats row yet.
    m_meta = df_m[["match_id", "matchweek", "kickoff_utc", "home_team", "away_team", "home_goals", "away_goals", "is_played"]]
    sides = []
    for is_home, team_col, opp_col in (
        (True, "home_team", "away_team"),
        (False, "away_team", "home_team"),
    ):
        side = m_meta[["match_id", "matchweek", "kickoff_utc", "home_team", "away_team", "home_goals", "away_goals", "is_played"]].copy()
        side["team"] = m_meta[team_col]
        side["opp_team"] = m_meta[opp_col]
        side["is_home"] = is_home
        sides.append(side)
    tm = pd.concat(sides, ignore_index=True)

    stat_cols = [
        "xg", "xgot", "total_shots", "shots_on_target", "big_chances",
        "big_chances_missed", "touches_in_box", "possession", "final_third_entries",
        "through_balls", "tackles", "interceptions", "recoveries", "clearances",
        "errors_leading_to_shot", "goalkeeper_saves", "goals_prevented", "red_cards",
        "weighted_player_rating",
    ]
    stats = team_stats[["match_id", "team"] + [c for c in stat_cols if c in team_stats.columns]].copy()
    tm = tm.merge(stats, on=["match_id", "team"], how="left", validate="many_to_one")
    opp_stats = stats.rename(columns={"team": "opp_team", **{c: f"opp_{c}" for c in stats.columns if c not in ("match_id", "team")}})
    tm = tm.merge(opp_stats, on=["match_id", "opp_team"], how="left", validate="many_to_one")

    # Player aggregates are historical-only and optional. Keep them as compact
    # context features without requiring player rows for upcoming fixtures.
    if not player_stats.empty:
        ps = player_stats.copy()
        ps["mins_safe"] = pd.to_numeric(ps["minutes_played"], errors="coerce").clip(lower=0).fillna(0)
        ps["weighted_rating_num"] = pd.to_numeric(ps["rating"], errors="coerce").fillna(0) * ps["mins_safe"]
        p_agg = ps.groupby(["match_id", "team"], as_index=False).agg(
            player_xg_sum=("xg", "sum"), player_xa_sum=("xa", "sum"),
            player_key_passes_sum=("key_passes", "sum"), player_mins_sum=("mins_safe", "sum"),
            player_w_rating_num=("weighted_rating_num", "sum"),
        )
        p_agg["player_mins_weighted_rating"] = np.where(
            p_agg["player_mins_sum"] > 0,
            p_agg["player_w_rating_num"] / p_agg["player_mins_sum"], np.nan,
        )
        tm = tm.merge(
            p_agg[["match_id", "team", "player_xg_sum", "player_xa_sum", "player_key_passes_sum", "player_mins_weighted_rating"]],
            on=["match_id", "team"], how="left", validate="many_to_one",
        )
    else:
        tm["player_xg_sum"] = np.nan
        tm["player_xa_sum"] = np.nan
        tm["player_key_passes_sum"] = np.nan
        tm["player_mins_weighted_rating"] = np.nan

    played_flag = tm["is_played"].to_numpy(dtype=bool)
    gf_raw = pd.to_numeric(
        np.where(tm["team"] == tm["home_team"], tm["home_goals"], tm["away_goals"]),
        errors="coerce",
    )
    ga_raw = pd.to_numeric(
        np.where(tm["team"] == tm["home_team"], tm["away_goals"], tm["home_goals"]),
        errors="coerce",
    )
    tm["goals_for"] = np.where(played_flag, gf_raw, np.nan)
    tm["goals_against"] = np.where(played_flag, ga_raw, np.nan)
    tm["points"] = np.where(
        ~played_flag,
        np.nan,
        np.where(
            tm["goals_for"] > tm["goals_against"], 3.0,
            np.where(tm["goals_for"] == tm["goals_against"], 1.0, 0.0)
        ),
    )

    shots_num = pd.to_numeric(tm["total_shots"], errors="coerce")
    xg_num = pd.to_numeric(tm["xg"], errors="coerce")
    xgot_num = pd.to_numeric(tm["xgot"], errors="coerce")
    gf_num = pd.to_numeric(tm["goals_for"], errors="coerce")
    opp_shots_num = pd.to_numeric(tm["opp_total_shots"], errors="coerce")
    opp_xg_num = pd.to_numeric(tm["opp_xg"], errors="coerce")

    tm["xg_per_shot"] = np.where(shots_num > 0, xg_num / shots_num, np.nan)
    tm["opp_xg_per_shot"] = np.where(opp_shots_num > 0, opp_xg_num / opp_shots_num, np.nan)
    tm["xgot_minus_xg"] = xgot_num - xg_num
    tm["goals_minus_xg"] = np.where(played_flag, gf_num - xg_num, np.nan)

    # Use actual kickoff order so rescheduled fixtures follow the chronology teams faced.
    tm = tm.sort_values(["team", "kickoff_utc", "matchweek", "match_id"]).reset_index(drop=True)

    prev_kickoff = tm.groupby("team")["kickoff_utc"].shift(1)
    rest_days = ((tm["kickoff_utc"] - prev_kickoff).dt.total_seconds() / 86400.0).clip(lower=1.0, upper=21.0)

    metric_cols = [
        "goals_for", "goals_against", "points", "xg", "xgot", "xg_per_shot",
        "xgot_minus_xg", "goals_minus_xg", "total_shots", "shots_on_target",
        "big_chances", "big_chances_missed", "touches_in_box", "possession",
        "final_third_entries", "through_balls", "tackles", "interceptions",
        "errors_leading_to_shot", "goalkeeper_saves", "goals_prevented",
        "red_cards", "weighted_player_rating", "player_xa_sum",
        "player_xg_sum", "player_key_passes_sum", "player_mins_weighted_rating",
        "opp_xg", "opp_xgot", "opp_xg_per_shot", "opp_total_shots",
        "opp_shots_on_target", "opp_big_chances", "opp_goals_prevented",
    ]
    for col in metric_cols:
        if col not in tm.columns:
            tm[col] = np.nan

    new_tm_cols = {"rest_days": rest_days}
    for col in metric_cols:
        s = pd.to_numeric(tm[col], errors="coerce")
        shifted = s.groupby(tm["team"]).shift(1)
        new_tm_cols[f"{col}_exp"] = shifted.groupby(tm["team"]).transform(
            lambda x: x.expanding(min_periods=1).mean()
        )
        new_tm_cols[f"{col}_r3"] = shifted.groupby(tm["team"]).transform(
            lambda x: x.rolling(3, min_periods=1).mean()
        )

    tm = pd.concat([tm, pd.DataFrame(new_tm_cols, index=tm.index)], axis=1)
    feat_cols = list(new_tm_cols.keys())

    home_df = tm[tm["team"] == tm["home_team"]][["match_id"] + feat_cols].rename(
        columns={c: f"home_{c}" for c in feat_cols}
    )
    away_df = tm[tm["team"] == tm["away_team"]][["match_id"] + feat_cols].rename(
        columns={c: f"away_{c}" for c in feat_cols}
    )

    out = df_m.merge(home_df, on="match_id", how="left").merge(away_df, on="match_id", how="left")

    feature_cols = []
    # Explicit xGA/xGOT-allowed names make the attack-vs-defence matchup clear.
    out["home_xga_exp"] = out["home_opp_xg_exp"]
    out["away_xga_exp"] = out["away_opp_xg_exp"]
    out["home_xgot_allowed_exp"] = out["home_opp_xgot_exp"]
    out["away_xgot_allowed_exp"] = out["away_opp_xgot_exp"]
    cutoff_mask = training_mask(df_m, target_season, training_cutoff_week)
    cutoff_match_ids = df_m.loc[cutoff_mask, "match_id"]
    baseline_stats = team_stats[team_stats["match_id"].isin(cutoff_match_ids)]
    xg_baseline = pd.to_numeric(baseline_stats["xg"], errors="coerce").mean()
    xgot_baseline = pd.to_numeric(baseline_stats["xgot"], errors="coerce").mean()
    # Neutral fallbacks are needed only before the training sample has usable
    # league-wide stats. xGOT gets its own scale; it is not xG.
    xg_baseline = float(xg_baseline) if pd.notna(xg_baseline) and xg_baseline > 0 else 1.35
    xgot_baseline = float(xgot_baseline) if pd.notna(xgot_baseline) and xgot_baseline > 0 else 1.0
    out["league_xg_baseline"] = xg_baseline
    out["league_xgot_baseline"] = xgot_baseline
    out["home_matchup_xg"] = out["home_xg_exp"] * out["away_xga_exp"] / xg_baseline
    out["away_matchup_xg"] = out["away_xg_exp"] * out["home_xga_exp"] / xg_baseline
    out["home_matchup_xgot"] = out["home_xgot_exp"] * out["away_xgot_allowed_exp"] / xgot_baseline
    out["away_matchup_xgot"] = out["away_xgot_exp"] * out["home_xgot_allowed_exp"] / xgot_baseline
    # SofaScore/Opta GP is xGOT faced minus goals conceded: positive is good
    # goalkeeping and therefore opposing-attack resistance.
    out["home_opponent_gk_prevented"] = out["away_goals_prevented_exp"]
    out["away_opponent_gk_prevented"] = out["home_goals_prevented_exp"]
    # The goal models combine these matchup terms and signed goalkeeper effect
    # into the final expected-goals prediction by fitting their coefficients.
    diff_keys = [
        "goals_for_exp", "goals_against_exp", "points_exp",
        "xg_exp", "xgot_exp", "xg_per_shot_exp", "xgot_minus_xg_exp",
        "goals_minus_xg_exp", "opp_xg_exp", "opp_xgot_exp",
        "opp_xg_per_shot_exp", "xg_r3", "xgot_r3", "xg_per_shot_r3",
        "opp_xg_r3", "opp_xgot_r3", "big_chances_exp", "opp_big_chances_exp",
        "shots_on_target_exp", "touches_in_box_exp", "possession_exp",
        "weighted_player_rating_exp", "player_mins_weighted_rating_exp",
        "player_xg_sum_exp", "player_xa_sum_exp", "player_key_passes_sum_exp",
        "goals_prevented_exp",
    ]
    extra_cols = {f"diff_{key}": out[f"home_{key}"] - out[f"away_{key}"] for key in diff_keys}
    extra_cols["diff_rest_days"] = out["home_rest_days"] - out["away_rest_days"]
    # One scalar interaction feature: home attack-vs-defence xG edge.
    # xGOT and signed goalkeeper goals prevented remain separate model inputs.
    extra_cols["diff_matchup_xg"] = out["home_matchup_xg"] - out["away_matchup_xg"]

    target_1x2_arr = np.full(len(out), np.nan, dtype=object)
    played_mask_arr = out["is_played"].to_numpy(dtype=bool)
    h_goals_arr = pd.to_numeric(out["home_goals"], errors="coerce").to_numpy()
    a_goals_arr = pd.to_numeric(out["away_goals"], errors="coerce").to_numpy()

    target_1x2_arr[played_mask_arr & (h_goals_arr > a_goals_arr)] = "H"
    target_1x2_arr[played_mask_arr & (h_goals_arr == a_goals_arr)] = "D"
    target_1x2_arr[played_mask_arr & (h_goals_arr < a_goals_arr)] = "A"
    extra_cols["target_1x2"] = target_1x2_arr

    out = pd.concat([out, pd.DataFrame(extra_cols, index=out.index)], axis=1)

    selected_side_cols = [
        "home_xg_exp", "away_xg_exp", "home_xgot_exp", "away_xgot_exp",
        "home_xg_per_shot_exp", "away_xg_per_shot_exp",
        "home_xgot_minus_xg_exp", "away_xgot_minus_xg_exp",
        "home_opp_xg_exp", "away_opp_xg_exp", "home_opp_xgot_exp", "away_opp_xgot_exp",
        "home_opp_xg_per_shot_exp", "away_opp_xg_per_shot_exp",
        "home_goals_for_exp", "away_goals_for_exp",
        "home_goals_against_exp", "away_goals_against_exp",
        "home_big_chances_exp", "away_big_chances_exp",
        "home_weighted_player_rating_exp", "away_weighted_player_rating_exp",
        "home_player_xa_sum_exp", "away_player_xa_sum_exp",
    ]
    feature_cols = list(dict.fromkeys([f"diff_{key}" for key in diff_keys] + [
        "diff_rest_days", *selected_side_cols, "diff_matchup_xg",
    ]))

    model_feature_cols = feature_cols
    train_mask = training_mask(out, target_season, training_cutoff_week)
    medians = out.loc[train_mask, model_feature_cols].median()
    out[model_feature_cols] = out[model_feature_cols].fillna(medians).fillna(0.0)

    return out, model_feature_cols


def next_incomplete_matchweek(matches: pd.DataFrame):
    """Return the active unfinished round, ignoring postponed fixtures in old rounds."""
    if matches.empty:
        return None
    weeks = pd.to_numeric(matches["matchweek"], errors="coerce")
    played = matches["home_goals"].notna() & matches["away_goals"].notna()
    last_played = weeks[played].max()
    incomplete = sorted(int(w) for w in weeks[~played].dropna().unique())
    if not incomplete:
        return None
    if pd.isna(last_played):
        return incomplete[0]
    current_candidates = [w for w in incomplete if w >= int(last_played)]
    return current_candidates[0] if current_candidates else None


def poisson_score_and_1x2(lam_h: float, lam_a: float, max_goals: int = 5):
    lam_h = float(np.clip(lam_h, 0.05, 6.0))
    lam_a = float(np.clip(lam_a, 0.05, 6.0))

    p_h = np.array([math.exp(-lam_h) * (lam_h ** i) / math.factorial(i) for i in range(max_goals + 1)])
    p_a = np.array([math.exp(-lam_a) * (lam_a ** j) / math.factorial(j) for j in range(max_goals + 1)])
    p_h = p_h / p_h.sum()
    p_a = p_a / p_a.sum()

    mat = np.outer(p_h, p_a)
    best_i, best_j = np.unravel_index(np.argmax(mat), mat.shape)

    prob_h = float(np.tril(mat, -1).sum())
    prob_d = float(np.trace(mat))
    prob_a = float(np.triu(mat, 1).sum())
    total = prob_h + prob_d + prob_a
    return f"{best_i}-{best_j}", (prob_h / total, prob_d / total, prob_a / total)


def xg_side(h_xg: float, a_xg: float, draw_tol: float = 0.25) -> str:
    diff = h_xg - a_xg
    if abs(diff) <= draw_tol:
        return "D"
    return "H" if diff > 0 else "A"


def pick_1x2(ph: float, pd_prob: float, pa: float, tie_tol: float = 0.015) -> str:
    probs = [("H", ph), ("D", pd_prob), ("A", pa)]
    probs_sorted = sorted(probs, key=lambda x: x[1], reverse=True)
    if abs(probs_sorted[0][1] - probs_sorted[1][1]) <= tie_tol:
        return f"{probs_sorted[0][0]}?"
    return probs_sorted[0][0]


def main():
    engine = get_engine()
    matches, team_stats, player_stats = load_data(engine)
    season = latest_season(matches)
    season_matches = matches[matches["season"].astype(str) == str(season)].copy()
    week = next_incomplete_matchweek(season_matches)
    if week is None:
        print("The season is complete; there are no upcoming fixtures to predict.")
        return
    data, feature_cols = build_features(
        matches, team_stats, player_stats,
        training_cutoff_week=week - 1, target_season=season,
    )

    train_df = data.loc[training_mask(data, season, week)].copy()
    test_df = data[
        (data["season"].astype(str) == str(season))
        & (data["matchweek"] == week)
    ].copy()
    if train_df.empty or test_df.empty:
        print(f"Not enough completed data to forecast Matchweek {week}.")
        return

    print(
        f"Train (prior seasons + {season} MW 1-{week - 1}): {len(train_df)} matches | "
        f"Forecast (MW {week}): {len(test_df)} fixtures ({int(test_df['is_played'].sum())} played, {int((~test_df['is_played']).sum())} upcoming) | "
        f"Features: {len(feature_cols)}"
    )

    pois_h = Pipeline([
        ("scaler", StandardScaler()),
        ("reg", PoissonRegressor(alpha=0.25, max_iter=1000)),
    ])
    pois_a = Pipeline([
        ("scaler", StandardScaler()),
        ("reg", PoissonRegressor(alpha=0.25, max_iter=1000)),
    ])
    pois_h.fit(train_df[feature_cols], train_df["home_goals"])
    pois_a.fit(train_df[feature_cols], train_df["away_goals"])

    pred_hg = pois_h.predict(test_df[feature_cols])
    pred_ag = pois_a.predict(test_df[feature_cols])

    clf_lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.5, max_iter=1000)),
    ])
    clf_hgb = HistGradientBoostingClassifier(
        max_iter=80,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=8,
        random_state=42,
    )

    clf_lr.fit(train_df[feature_cols], train_df["target_1x2"])
    clf_hgb.fit(train_df[feature_cols], train_df["target_1x2"])

    probs_lr = clf_lr.predict_proba(test_df[feature_cols])
    probs_hgb = clf_hgb.predict_proba(test_df[feature_cols])

    lr_classes = list(clf_lr.classes_)
    hgb_classes = list(clf_hgb.classes_)

    rows = []
    p_blend_adh = []
    clean_preds = []
    played_indices = []

    for idx_pos, ((_, r), lh, la, p_l, p_g) in enumerate(
        zip(test_df.iterrows(), pred_hg, pred_ag, probs_lr, probs_hgb)
    ):
        score_str, (ph_p, pd_p, pa_p) = poisson_score_and_1x2(lh, la)

        ph_l = float(p_l[lr_classes.index("H")]) if "H" in lr_classes else 0.0
        pd_l = float(p_l[lr_classes.index("D")]) if "D" in lr_classes else 0.0
        pa_l = float(p_l[lr_classes.index("A")]) if "A" in lr_classes else 0.0

        ph_g = float(p_g[hgb_classes.index("H")]) if "H" in hgb_classes else 0.0
        pd_g = float(p_g[hgb_classes.index("D")]) if "D" in hgb_classes else 0.0
        pa_g = float(p_g[hgb_classes.index("A")]) if "A" in hgb_classes else 0.0

        ph_b = 0.4 * ph_p + 0.3 * ph_l + 0.3 * ph_g
        pd_b = 0.4 * pd_p + 0.3 * pd_l + 0.3 * pd_g
        pa_b = 0.4 * pa_p + 0.3 * pa_l + 0.3 * pa_g

        top_label = ["H", "D", "A"][int(np.argmax([ph_b, pd_b, pa_b]))]
        clean_preds.append(top_label)
        pred_1x2 = pick_1x2(ph_b, pd_b, pa_b)

        if bool(r["is_played"]):
            played_indices.append(idx_pos)
            p_blend_adh.append([pa_b, pd_b, ph_b])
            act_score_str = f"{int(r['home_goals'])}-{int(r['away_goals'])}"
            act_1x2_str = str(r["target_1x2"])
        else:
            act_score_str = "UPCOMING"
            act_1x2_str = "-"

        ah_xg = float(r["actual_home_xg"]) if pd.notna(r["actual_home_xg"]) else np.nan
        aa_xg = float(r["actual_away_xg"]) if pd.notna(r["actual_away_xg"]) else np.nan
        act_xg_str = f"{ah_xg:.2f}-{aa_xg:.2f}" if (not np.isnan(ah_xg) and not np.isnan(aa_xg)) else "N/A"

        rows.append({
            "mw": r["matchweek"],
            "match": f"{r['home_team']} vs {r['away_team']}",
            "actual_score": act_score_str,
            "actual_xg": act_xg_str,
            "actual_1x2": act_1x2_str,
            "exp_goals": f"{lh:.2f}-{la:.2f}",
            "top_score": score_str,
            "pred_1x2": pred_1x2,
            "P(H/D/A)": f"{ph_b:.3f}/{pd_b:.3f}/{pa_b:.3f}",
        })

    if played_indices:
        p_test = test_df.iloc[played_indices]
        p_hg = pred_hg[played_indices]
        p_ag = pred_ag[played_indices]
        p_clean = [clean_preds[i] for i in played_indices]

        valid_xg_mask = p_test["actual_home_xg"].notna() & p_test["actual_away_xg"].notna()
        if valid_xg_mask.any():
            act_h_xg_arr = p_test.loc[valid_xg_mask, "actual_home_xg"].astype(float).to_numpy()
            act_a_xg_arr = p_test.loc[valid_xg_mask, "actual_away_xg"].astype(float).to_numpy()
            pred_h_xg_arr = p_hg[valid_xg_mask.to_numpy()]
            pred_a_xg_arr = p_ag[valid_xg_mask.to_numpy()]

            xg_mae_h = mean_absolute_error(act_h_xg_arr, pred_h_xg_arr)
            xg_mae_a = mean_absolute_error(act_a_xg_arr, pred_a_xg_arr)
            act_xg_sides = [xg_side(h, a) for h, a in zip(act_h_xg_arr, act_a_xg_arr)]
            pred_xg_sides = [xg_side(h, a) for h, a in zip(pred_h_xg_arr, pred_a_xg_arr)]
            xg_dir_acc = accuracy_score(act_xg_sides, pred_xg_sides)
            xg_summary = f"xG MAE H/A: {xg_mae_h:.3f}/{xg_mae_a:.3f} | xG Direction Acc: {xg_dir_acc:.3f}"
        else:
            xg_summary = "xG MAE: N/A"

        print(
            f"\n[Goal & xG Evaluation - MW {week} played fixtures ({len(played_indices)})] "
            f"Goal MAE H/A: {mean_absolute_error(p_test['home_goals'], p_hg):.3f}/{mean_absolute_error(p_test['away_goals'], p_ag):.3f} | "
            f"{xg_summary}"
        )

        acc = accuracy_score(p_test["target_1x2"], p_clean)
        ll = log_loss(p_test["target_1x2"], p_blend_adh, labels=["A", "D", "H"])
        print(f"[1/X/2 Evaluation - MW {week} played fixtures ({len(played_indices)})] Accuracy: {acc:.3f} | LogLoss: {ll:.3f}\n")

    res_df = pd.DataFrame(rows)
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()

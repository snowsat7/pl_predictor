# Premier League Match Predictor

A small Python project that predicts Premier League match goals and 1X2 outcomes, then displays completed-week results in a local dashboard.

## Current evaluation

The command-line baseline currently trains on **Matchweeks 1–10** and evaluates **Matchweek 11**. The intended next step is an expanding, week-by-week backtest: train on Matchweeks 1–15 and predict 16, then train on 1–16 and predict 17, continuing one matchweek at a time. That walk-forward evaluation is planned; the fixed command-line split is still the current baseline.

The dashboard can evaluate a selected completed matchweek using all earlier completed matchweeks for training. Its 1X2 hit/miss label refers only to the predicted match outcome. “Most likely score” is the model’s modal scoreline, not an exact-score hit-rate metric.

## How it works

- `sync_season.py` fetches fixtures for all 38 matchweeks from the SofaScore season API and upserts them into PostgreSQL. It refreshes the local JSON cache as it goes. If direct API requests are blocked, it opens a browser fallback; complete any verification page and press Enter in the terminal.
- `pipeline.py` builds pre-match rolling features, fits two Poisson goal models plus Logistic Regression and HistGradientBoosting 1X2 classifiers, and blends their outcome probabilities (40% Poisson, 30% Logistic Regression, 30% HistGradientBoosting).
- `dashboard.py` serves the local web app at `http://127.0.0.1:8000`. Select a completed matchweek, refresh results from the database, or click a fixture to see model expected goals, actual match xG and basic match statistics.
- `schema.sql` creates the empty PostgreSQL tables. Match data itself is fetched by the sync script.

## The 52 model features

`exp` means the expanding average of a team’s previous matches. `r3` means the average over its previous three matches. `diff_*` means the home-team value minus the away-team value. None of these feature names refers to the target match’s post-match statistics.

### Home-minus-away differences (28)

| Feature | Meaning |
|---|---|
| `diff_rest_days` | Difference in days of rest before the fixture. |
| `diff_goals_for_exp` | Difference in average goals scored. |
| `diff_goals_against_exp` | Difference in average goals conceded. |
| `diff_points_exp` | Difference in average league points earned per match. |
| `diff_xg_exp` | Difference in average expected goals (xG). |
| `diff_xgot_exp` | Difference in average expected goals on target (xGOT). |
| `diff_xg_per_shot_exp` | Difference in average xG per shot. |
| `diff_xgot_minus_xg_exp` | Difference in average xGOT minus xG. |
| `diff_goals_minus_xg_exp` | Difference in average goals scored minus xG. |
| `diff_opp_xg_exp` | Difference in average opponent xG faced. |
| `diff_opp_xgot_exp` | Difference in average opponent xGOT faced. |
| `diff_opp_xg_per_shot_exp` | Difference in average opponent xG per shot. |
| `diff_xg_r3` | Difference in xG average over the previous three matches. |
| `diff_xgot_r3` | Difference in xGOT average over the previous three matches. |
| `diff_xg_per_shot_r3` | Difference in xG per shot over the previous three matches. |
| `diff_opp_xg_r3` | Difference in opponent xG faced over the previous three matches. |
| `diff_opp_xgot_r3` | Difference in opponent xGOT faced over the previous three matches. |
| `diff_big_chances_exp` | Difference in average big chances created. |
| `diff_opp_big_chances_exp` | Difference in average big chances conceded to opponents. |
| `diff_shots_on_target_exp` | Difference in average shots on target. |
| `diff_touches_in_box_exp` | Difference in average touches in the opposition box. |
| `diff_possession_exp` | Difference in average possession. |
| `diff_weighted_player_rating_exp` | Difference in average team player rating, weighted by minutes. |
| `diff_player_mins_weighted_rating_exp` | Difference in the average minutes-weighted player rating from player match data. |
| `diff_player_xg_sum_exp` | Difference in average summed player xG per team match. |
| `diff_player_xa_sum_exp` | Difference in average summed player expected assists (xA) per team match. |
| `diff_player_key_passes_sum_exp` | Difference in average summed player key passes per team match. |
| `diff_goals_prevented_exp` | Difference in average goals prevented. |

### Home-team and away-team history (24)

| Feature | Meaning |
|---|---|
| `home_xg_exp` | Home team’s average xG. |
| `away_xg_exp` | Away team’s average xG. |
| `home_xgot_exp` | Home team’s average xGOT. |
| `away_xgot_exp` | Away team’s average xGOT. |
| `home_xg_per_shot_exp` | Home team’s average xG per shot. |
| `away_xg_per_shot_exp` | Away team’s average xG per shot. |
| `home_xgot_minus_xg_exp` | Home team’s average xGOT minus xG. |
| `away_xgot_minus_xg_exp` | Away team’s average xGOT minus xG. |
| `home_opp_xg_exp` | Average xG produced by the home team’s previous opponents. |
| `away_opp_xg_exp` | Average xG produced by the away team’s previous opponents. |
| `home_opp_xgot_exp` | Average xGOT produced by the home team’s previous opponents. |
| `away_opp_xgot_exp` | Average xGOT produced by the away team’s previous opponents. |
| `home_opp_xg_per_shot_exp` | Average opponent xG per shot faced by the home team. |
| `away_opp_xg_per_shot_exp` | Average opponent xG per shot faced by the away team. |
| `home_goals_for_exp` | Home team’s average goals scored. |
| `away_goals_for_exp` | Away team’s average goals scored. |
| `home_goals_against_exp` | Home team’s average goals conceded. |
| `away_goals_against_exp` | Away team’s average goals conceded. |
| `home_big_chances_exp` | Home team’s average big chances created. |
| `away_big_chances_exp` | Away team’s average big chances created. |
| `home_weighted_player_rating_exp` | Home team’s average minutes-weighted player rating. |
| `away_weighted_player_rating_exp` | Away team’s average minutes-weighted player rating. |
| `home_player_xa_sum_exp` | Home team’s average summed player xA per match. |
| `away_player_xa_sum_exp` | Away team’s average summed player xA per match. |

## Run locally

Requirements: Python 3.11 or later and PostgreSQL.

1. Create and activate a virtual environment, then install dependencies:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   playwright install chromium
   ```

2. Create a local database and its empty tables:

   ```powershell
   createdb -U postgres premier_league_ml
   psql -U postgres -d premier_league_ml -f schema.sql
   ```

3. Set database connection values in the current PowerShell session. The database name, user, host and port below are the defaults; set the password locally if your PostgreSQL account requires one:

   ```powershell
   $env:PL_DB_NAME = "premier_league_ml"
   $env:PL_DB_USER = "postgres"
   $env:PL_DB_PASSWORD = "your-local-password"
   $env:PL_DB_HOST = "localhost"
   $env:PL_DB_PORT = "5432"
   ```

4. Fetch the current season and populate PostgreSQL:

   ```powershell
   python sync_season.py
   ```

5. Start the dashboard in a second terminal:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   python dashboard.py
   ```

   Open `http://127.0.0.1:8000` in a browser. To run the fixed 10-matchweek/1-matchweek command-line evaluation instead, run `python pipeline.py`.



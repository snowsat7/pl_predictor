# Premier League Match Predictor

A small Python project that predicts Premier League match goals and 1X2 outcomes, then displays completed-week results in a local dashboard.

## Current evaluation

The dashboard defaults to the active unfinished matchweek. Use the matchweek selector to review earlier completed rounds; each historical round is recomputed using only completed fixtures from earlier matchweeks. Forecasts cover every fixture in the selected round. Once the active round is complete, the default view moves to the next unfinished round. Results from played fixtures are shown as 1X2 hit/miss; pending fixtures have no outcome evaluation yet.

The latest current-season evaluation below tests Matchweeks 11–16 (60 fixtures). Each round is forecast using only data available before that round; model training also includes earlier completed matches from the two prior seasons with the season weights described below. The ensemble picked the correct 1X2 outcome in 26/60 matches (43.3%), with log loss 1.035. Its weighted home-goal MAE was 0.931 and away-goal MAE was 0.872. Component accuracy / log loss: Poisson 46.7% / 1.033, Logistic Regression 50.0% / 1.038, HistGradientBoosting 41.7% / 1.090, and ensemble 43.3% / 1.035.

Probability calibration groups all 180 forecast outcome probabilities (home, draw and away for each of the 60 fixtures) into five-percentage-point bins and compares each probability with whether that outcome occurred. This is not just the hit rate of the single highest-probability pick. Results: 15–20%: 4/18 (22.2%); 20–25%: 8/34 (23.5%); 25–30%: 9/31 (29.0%); 30–35%: 11/29 (37.9%); 35–40%: 5/16 (31.2%); 40–45%: 6/13 (46.2%); 45–50%: 2/11 (18.2%); 50–55%: 2/9 (22.2%); 55–60%: 5/6 (83.3%); 60–65%: 6/8 (75.0%). The 65–70% and 70–75% bins each contain one forecast (1/1); higher bins were empty. Small bin counts make these rates noisy, and several bins are visibly miscalibrated. They are descriptive results from this six-week sample, not dependable estimates of future performance.

For decimal odds, the model-implied expected net return per unit stake is `probability × decimal odds − 1`, before any other costs. A value below zero means the model itself estimates a negative expected return for that selection. These evaluation results do not show that the model beats bookmaker prices: the comparison needs odds for the exact same outcome and time, and a much larger out-of-sample sample. Model probabilities are not betting advice and do not establish a reliable edge.

The dashboard trains on completed matches from the previous two seasons and the current season up to the forecast round. Training examples are weighted by season: 1.0 for the current season, 0.5 for the previous season and 0.25 for the season before that. Overall team averages use prior matches in kickoff order; differences over the previous three matches add a recent-form signal. Historical reviews are recomputed when selected; prediction snapshots are not stored. The 1X2 hit/miss label refers only to the predicted match outcome. “Most likely score” is the model’s modal scoreline, not an exact-score hit-rate metric.

A strict chronological walk-forward comparison over 2026/27 Matchweeks 1–15 (150 fixtures) gave the 53-feature version 48.7% 1X2 accuracy and 1.0307 log loss, compared with 46.7% and 1.0308 for the 52-feature baseline. The 46-feature version scored 46.7% and 1.034; the 17-feature version scored 43.3% and 1.033. The 53rd matchup feature added three correct outcomes in this sample. These are early results from one season and do not prove that any feature set is generally better.

## How it works

- `sync_season.py` fetches the 2024/25, 2025/26 and current Premier League seasons from the SofaScore API, including finished-match statistics, and upserts them into PostgreSQL. It refreshes season-specific local JSON caches as it goes. If direct API requests are blocked, it opens a browser fallback; complete any verification page and press Enter in the terminal.
- `pipeline.py` builds pre-match features from prior completed matches, fits two Poisson goal models plus Logistic Regression and HistGradientBoosting 1X2 classifiers, and blends their 1X2 probabilities with fixed weights of 40/30/30. The adaptive-weight experiment was not retained because it did not improve the walk-forward results and made week changes much slower.
- `dashboard.py` serves the local web app at `http://127.0.0.1:8000`. It defaults to the active unfinished matchweek and lets you select earlier completed matchweeks for review. Refresh after syncing data to recalculate predictions. Click a fixture to see expected goals, actual match xG and basic match statistics.
- `schema.sql` creates the empty PostgreSQL tables. Match data itself is fetched by the sync script.

## The 53 model features

Expanding history features use completed matches before the fixture, in kickoff order across seasons. The `r3` features use the previous three matches. Every `diff_` feature is home minus away. The set retains the 52-feature baseline and adds one home-versus-away matchup xG edge.

| Feature | Meaning |
|---|---|
| `home_xg_exp`, `away_xg_exp` | Each team's average xG created. |
| `home_xgot_exp`, `away_xgot_exp` | Each team's average xGOT. |
| `home_xg_per_shot_exp`, `away_xg_per_shot_exp` | Average xG per shot. |
| `home_xgot_minus_xg_exp`, `away_xgot_minus_xg_exp` | Average xGOT minus xG. |
| `home_opp_xg_exp`, `away_opp_xg_exp` | Average xG allowed by each team. |
| `home_opp_xgot_exp`, `away_opp_xgot_exp` | Average xGOT allowed by each team. |
| `home_opp_xg_per_shot_exp`, `away_opp_xg_per_shot_exp` | Average opponent xG per shot faced. |
| `home_goals_for_exp`, `away_goals_for_exp` | Average goals scored. |
| `home_goals_against_exp`, `away_goals_against_exp` | Average goals conceded. |
| `home_big_chances_exp`, `away_big_chances_exp` | Average big chances created. |
| `home_weighted_player_rating_exp`, `away_weighted_player_rating_exp` | Team player ratings weighted by minutes. |
| `home_player_xa_sum_exp`, `away_player_xa_sum_exp` | Average summed player expected assists. |
| `diff_rest_days` | Difference in rest days before the fixture. |
| `diff_goals_for_exp`, `diff_goals_against_exp`, `diff_points_exp` | Home-away differences in scoring, conceding and points. |
| `diff_xg_exp`, `diff_xgot_exp`, `diff_xg_per_shot_exp`, `diff_xgot_minus_xg_exp` | Home-away differences in chance creation and shot quality. |
| `diff_goals_minus_xg_exp` | Difference in goals scored relative to xG. |
| `diff_opp_xg_exp`, `diff_opp_xgot_exp`, `diff_opp_xg_per_shot_exp` | Home-away differences in defensive chance quality allowed. |
| `diff_xg_r3`, `diff_xgot_r3`, `diff_xg_per_shot_r3` | Recent home-away attacking differences over three matches. |
| `diff_opp_xg_r3`, `diff_opp_xgot_r3` | Recent home-away differences in xG and xGOT allowed. |
| `diff_big_chances_exp`, `diff_opp_big_chances_exp` | Differences in big chances created and allowed. |
| `diff_shots_on_target_exp`, `diff_touches_in_box_exp`, `diff_possession_exp` | Differences in shots on target, box touches and possession. |
| `diff_weighted_player_rating_exp`, `diff_player_mins_weighted_rating_exp` | Differences in team player rating averages. |
| `diff_player_xg_sum_exp`, `diff_player_xa_sum_exp`, `diff_player_key_passes_sum_exp` | Differences in player xG, xA and key passes. |
| `diff_goals_prevented_exp` | Difference in signed goalkeeper goals prevented. |
| `diff_matchup_xg` | Home matchup xG minus away matchup xG. Each side's matchup xG is attacking xG × opponent xGA ÷ the training-period league xG average. |

xG describes chance quality before the shot; xGOT is a post-shot measure for shots on target. They are not added together; xGOT and signed goalkeeper goals prevented remain separate inputs. Ensemble weights are fixed at 40% Poisson, 30% Logistic Regression and 30% HistGradientBoosting.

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

   Open `http://127.0.0.1:8000` in a browser. To run the command-line evaluation in `pipeline.py`, run `python pipeline.py`.



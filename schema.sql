CREATE TABLE IF NOT EXISTS matches (
    match_id BIGINT PRIMARY KEY,
    season VARCHAR(100) NOT NULL,
    matchweek INTEGER NOT NULL,
    kickoff_utc TIMESTAMP WITHOUT TIME ZONE,
    home_team VARCHAR(150) NOT NULL,
    away_team VARCHAR(150) NOT NULL,
    home_goals INTEGER,
    away_goals INTEGER,
    result CHAR(1) CHECK (result IN ('H', 'D', 'A')),
    status VARCHAR(40)
);

CREATE TABLE IF NOT EXISTS team_match_stats (
    id SERIAL PRIMARY KEY,
    match_id BIGINT NOT NULL REFERENCES matches(match_id) ON DELETE CASCADE,
    team VARCHAR(150) NOT NULL,
    is_home BOOLEAN NOT NULL,
    xg NUMERIC,
    xgot NUMERIC,
    total_shots INTEGER,
    shots_on_target INTEGER,
    big_chances INTEGER,
    big_chances_missed INTEGER,
    touches_in_box INTEGER,
    possession NUMERIC,
    final_third_entries INTEGER,
    through_balls INTEGER,
    tackles INTEGER,
    interceptions INTEGER,
    recoveries INTEGER,
    clearances INTEGER,
    errors_leading_to_shot INTEGER,
    goalkeeper_saves INTEGER,
    goals_prevented NUMERIC,
    yellow_cards INTEGER,
    red_cards INTEGER,
    weighted_player_rating NUMERIC,
    UNIQUE (match_id, is_home)
);

CREATE TABLE IF NOT EXISTS player_match_stats (
    id SERIAL PRIMARY KEY,
    match_id BIGINT NOT NULL REFERENCES matches(match_id) ON DELETE CASCADE,
    player_id BIGINT NOT NULL,
    player_name VARCHAR(150) NOT NULL,
    team VARCHAR(150) NOT NULL,
    is_home BOOLEAN NOT NULL,
    position VARCHAR(40),
    minutes_played INTEGER,
    rating NUMERIC,
    xg NUMERIC,
    xa NUMERIC,
    key_passes INTEGER,
    goals_prevented NUMERIC,
    recoveries INTEGER,
    clearances INTEGER,
    UNIQUE (match_id, player_id)
);

CREATE INDEX IF NOT EXISTS matches_matchweek_idx ON matches(matchweek);
CREATE INDEX IF NOT EXISTS team_match_stats_match_id_idx ON team_match_stats(match_id);
CREATE INDEX IF NOT EXISTS player_match_stats_match_id_idx ON player_match_stats(match_id);

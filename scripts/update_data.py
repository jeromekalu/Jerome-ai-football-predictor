import os
import json
import math
import logging
from datetime import date, timedelta, datetime, timezone
from pathlib import Path
from collections import defaultdict

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Jerome AI Football Predictor 3.0
# Preserves the existing data/predictions.json path and website-facing keys.

API = "https://api.football-data.org/v4"
TOKEN = os.getenv("FOOTBALL_DATA_TOKEN")
LEAGUES = os.getenv("FOOTBALL_LEAGUES", "PL,PD,BL1,SA,FL1,CL")

BASE = Path(__file__).resolve().parent.parent
OUTPUT = BASE / "data" / "predictions.json"

HISTORY_DAYS = int(os.getenv("HISTORY_DAYS", "240"))
FUTURE_DAYS = int(os.getenv("FUTURE_DAYS", "14"))
MAX_GOALS = 10
RECENCY_HALF_LIFE_DAYS = 60
SHRINKAGE_MATCHES = 5.0
DIXON_COLES_RHO = -0.06

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("jerome-ai")


def make_session():
    session = requests.Session()
    retry = Retry(
        total=4, connect=4, read=4, backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET"])
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


SESSION = make_session()


def fetch_matches(start, end):
    response = SESSION.get(
        f"{API}/matches",
        headers={"X-Auth-Token": TOKEN},
        params={"competitions": LEAGUES, "dateFrom": start, "dateTo": end},
        timeout=(10, 45)
    )
    response.raise_for_status()
    return response.json().get("matches", [])


def parse_date(value):
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
    except (TypeError, ValueError):
        return None


def poisson(mean, goals):
    if mean <= 0:
        return 1.0 if goals == 0 else 0.0
    return math.exp(-mean) * mean ** goals / math.factorial(goals)


def weighted_average(records, fallback, today):
    """Recency-weighted average, shrunk towards the league average."""
    if not records:
        return fallback

    weighted_total = 0.0
    weight_total = 0.0
    for value, match_date in records:
        age = max(0, (today - match_date).days) if match_date else 120
        weight = 0.5 ** (age / RECENCY_HALF_LIFE_DAYS)
        weighted_total += float(value) * weight
        weight_total += weight

    if weight_total <= 0:
        return fallback

    observed = weighted_total / weight_total
    effective_n = min(len(records), 20)
    reliability = effective_n / (effective_n + SHRINKAGE_MATCHES)
    return reliability * observed + (1.0 - reliability) * fallback


def collect_statistics(matches, today):
    stats = defaultdict(lambda: {
        "home_scored": [], "home_conceded": [],
        "away_scored": [], "away_conceded": []
    })
    league_home_records = []
    league_away_records = []

    for match in matches:
        if match.get("status") != "FINISHED":
            continue

        home = (match.get("homeTeam") or {}).get("name")
        away = (match.get("awayTeam") or {}).get("name")
        score = (match.get("score") or {}).get("fullTime") or {}
        hg, ag = score.get("home"), score.get("away")
        match_date = parse_date(match.get("utcDate"))

        if not home or not away or hg is None or ag is None or not match_date:
            continue

        hg, ag = int(hg), int(ag)
        stats[home]["home_scored"].append((hg, match_date))
        stats[home]["home_conceded"].append((ag, match_date))
        stats[away]["away_scored"].append((ag, match_date))
        stats[away]["away_conceded"].append((hg, match_date))
        league_home_records.append((hg, match_date))
        league_away_records.append((ag, match_date))

    league_home = weighted_average(league_home_records, 1.45, today)
    league_away = weighted_average(league_away_records, 1.15, today)
    return stats, league_home, league_away


def dixon_coles_factor(home_goals, away_goals, home_xg, away_xg):
    rho = DIXON_COLES_RHO
    if home_goals == 0 and away_goals == 0:
        factor = 1 - home_xg * away_xg * rho
    elif home_goals == 0 and away_goals == 1:
        factor = 1 + home_xg * rho
    elif home_goals == 1 and away_goals == 0:
        factor = 1 + away_xg * rho
    elif home_goals == 1 and away_goals == 1:
        factor = 1 - rho
    else:
        factor = 1.0
    return max(0.01, factor)


def build_score_matrix(home_xg, away_xg):
    matrix = []
    for h in range(MAX_GOALS + 1):
        row = []
        for a in range(MAX_GOALS + 1):
            probability = poisson(home_xg, h) * poisson(away_xg, a)
            probability *= dixon_coles_factor(h, a, home_xg, away_xg)
            row.append(probability)
        matrix.append(row)

    total = sum(sum(row) for row in matrix)
    if total <= 0:
        raise ValueError("Could not normalise score probabilities.")
    return [[value / total for value in row] for row in matrix]


def calculate_markets(matrix):
    home_win = draw = away_win = 0.0
    over_15 = over_25 = over_35 = 0.0
    btts_yes = 0.0

    for h, row in enumerate(matrix):
        for a, probability in enumerate(row):
            if h > a:
                home_win += probability
            elif h == a:
                draw += probability
            else:
                away_win += probability

            goals = h + a
            if goals >= 2:
                over_15 += probability
            if goals >= 3:
                over_25 += probability
            if goals >= 4:
                over_35 += probability
            if h > 0 and a > 0:
                btts_yes += probability

    return {
        "home_win": home_win * 100,
        "draw": draw * 100,
        "away_win": away_win * 100,
        "over_1_5": over_15 * 100,
        "under_1_5": (1 - over_15) * 100,
        "over_2_5": over_25 * 100,
        "under_2_5": (1 - over_25) * 100,
        "over_3_5": over_35 * 100,
        "under_3_5": (1 - over_35) * 100,
        "btts_yes": btts_yes * 100,
        "btts_no": (1 - btts_yes) * 100,
        "double_chance_1x": (home_win + draw) * 100,
        "double_chance_x2": (draw + away_win) * 100,
        "double_chance_12": (home_win + away_win) * 100
    }


def confidence_label(probabilities):
    best_market, best_probability = max(probabilities.items(), key=lambda item: item[1])
    if best_probability >= 80:
        level = "Very high"
    elif best_probability >= 70:
        level = "High"
    elif best_probability >= 60:
        level = "Moderate"
    else:
        level = "Low"
    return {
        "level": level,
        "top_market": best_market,
        "top_probability": round(best_probability, 1)
    }


def analyse(match, stats, league_home, league_away, today):
    home = (match.get("homeTeam") or {}).get("name")
    away = (match.get("awayTeam") or {}).get("name")
    if not home or not away:
        return None

    hs = stats.get(home, {})
    aws = stats.get(away, {})

    home_attack = weighted_average(hs.get("home_scored", []), league_home, today)
    home_defence = weighted_average(hs.get("home_conceded", []), league_away, today)
    away_attack = weighted_average(aws.get("away_scored", []), league_away, today)
    away_defence = weighted_average(aws.get("away_conceded", []), league_home, today)

    home_attack_strength = home_attack / max(league_home, 0.1)
    away_defence_strength = away_defence / max(league_home, 0.1)
    away_attack_strength = away_attack / max(league_away, 0.1)
    home_defence_strength = home_defence / max(league_away, 0.1)

    home_xg = league_home * math.sqrt(max(0.05, home_attack_strength * away_defence_strength))
    away_xg = league_away * math.sqrt(max(0.05, away_attack_strength * home_defence_strength))
    home_xg = max(0.15, min(4.5, home_xg))
    away_xg = max(0.15, min(4.5, away_xg))

    markets = calculate_markets(build_score_matrix(home_xg, away_xg))
    rounded = {key: round(value, 1) for key, value in markets.items()}

    # Original website keys are retained; additional market keys are additive.
    return {
        "home_team": home,
        "away_team": away,
        "competition": (match.get("competition") or {}).get("name"),
        "date": match.get("utcDate"),
        "status": match.get("status"),
        "home_xg": round(home_xg, 2),
        "away_xg": round(away_xg, 2),
        "probabilities": rounded,
        "confidence": confidence_label(rounded)
    }


def main():
    if not TOKEN:
        raise RuntimeError(
            "FOOTBALL_DATA_TOKEN secret is missing. Add it in "
            "GitHub Settings > Secrets and variables > Actions."
        )

    today = date.today()
    history_start = today - timedelta(days=HISTORY_DAYS)
    future_end = today + timedelta(days=FUTURE_DAYS)

    log.info("Downloading historical results...")
    history = fetch_matches(history_start.isoformat(), today.isoformat())

    log.info("Downloading upcoming fixtures...")
    fixtures = fetch_matches(today.isoformat(), future_end.isoformat())

    finished = [m for m in history if m.get("status") == "FINISHED"]
    if not finished:
        log.warning("No finished matches found; league-average fallbacks will be used.")

    stats, league_home, league_away = collect_statistics(finished, today)
    upcoming = [
        m for m in fixtures
        if m.get("status") in ("SCHEDULED", "TIMED")
    ]

    predictions = []
    for match in upcoming:
        try:
            prediction = analyse(match, stats, league_home, league_away, today)
            if prediction:
                predictions.append(prediction)
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
            log.warning("Skipping one fixture: %s", error)

    predictions.sort(key=lambda item: item.get("date") or "")

    result = {
        "website": "AI Football Predictor",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "model": "Recency-weighted Poisson + Dixon-Coles",
        "matches_analysed": len(finished),
        "fixtures_count": len(predictions),
        "predictions": predictions
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temp_output = OUTPUT.with_suffix(".json.tmp")
    temp_output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
    temp_output.replace(OUTPUT)

    log.info("Successfully saved %s predictions to %s", len(predictions), OUTPUT)


if __name__ == "__main__":
    main()
    

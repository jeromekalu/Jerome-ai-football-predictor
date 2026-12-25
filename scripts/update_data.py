import os
import json
import math
from datetime import date, timedelta, datetime, timezone
from pathlib import Path

import requests

# Jerome AI Football Predictor 2.0
# Keeps the existing output path and the existing website JSON keys.

API = "https://api.football-data.org/v4"
TOKEN = os.getenv("FOOTBALL_DATA_TOKEN")

# Competitions enabled on the football-data.org account.
LEAGUES = "PL,PD,BL1,SA,FL1,CL"

BASE = Path(__file__).resolve().parent.parent
OUTPUT = BASE / "data" / "predictions.json"

HISTORY_DAYS = 180
FUTURE_DAYS = 14
RECENT_HALF_LIFE_DAYS = 60
MAX_GOALS = 12
SHRINKAGE_MATCHES = 5.0


def fetch_matches(start, end):
    """Download matches for the configured competitions and date range."""
    response = requests.get(
        f"{API}/matches",
        headers={"X-Auth-Token": TOKEN},
        params={
            "competitions": LEAGUES,
            "dateFrom": start,
            "dateTo": end,
        },
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    return payload.get("matches", [])


def match_date(match):
    """Convert the API UTC date into a date object."""
    value = match.get("utcDate")
    if not value:
        return date.today()
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
    except (TypeError, ValueError):
        return date.today()


def poisson(mean, goals):
    """Poisson probability for an exact goal count."""
    if mean <= 0:
        return 1.0 if goals == 0 else 0.0
    return math.exp(-mean) * (mean ** goals) / math.factorial(goals)


def weighted_average(items, fallback, reference_day):
    """
    Recency-weighted average.
    A match from 60 days ago has half the weight of a match from today.
    """
    if not items:
        return fallback

    weighted_total = 0.0
    total_weight = 0.0

    for item in items:
        age_days = max(0, (reference_day - item["date"]).days)
        weight = 0.5 ** (age_days / RECENT_HALF_LIFE_DAYS)
        weighted_total += item["value"] * weight
        total_weight += weight

    return weighted_total / total_weight if total_weight else fallback


def add_stat(container, team, key, value, played_on):
    team_stats = container.setdefault(team, {})
    team_stats.setdefault(key, []).append({
        "value": value,
        "date": played_on,
    })


def team_statistics(matches):
    """
    Build team statistics by competition and across all competitions.
    Home and away records are kept separately.
    """
    stats = {
        "ALL": {},
        "BY_COMPETITION": {},
    }

    for match in matches:
        if match.get("status") != "FINISHED":
            continue

        home = match.get("homeTeam", {}).get("name")
        away = match.get("awayTeam", {}).get("name")
        score = match.get("score", {}).get("fullTime", {})
        home_goals = score.get("home")
        away_goals = score.get("away")

        if (
            not home or not away
            or home_goals is None or away_goals is None
        ):
            continue

        competition = match.get("competition", {}).get("code") or "UNKNOWN"
        played_on = match_date(match)

        scopes = [
            stats["ALL"],
            stats["BY_COMPETITION"].setdefault(competition, {}),
        ]

        for scope in scopes:
            add_stat(scope, home, "scored", home_goals, played_on)
            add_stat(scope, home, "conceded", away_goals, played_on)
            add_stat(scope, home, "home_scored", home_goals, played_on)
            add_stat(scope, home, "home_conceded", away_goals, played_on)

            add_stat(scope, away, "scored", away_goals, played_on)
            add_stat(scope, away, "conceded", home_goals, played_on)
            add_stat(scope, away, "away_scored", away_goals, played_on)
            add_stat(scope, away, "away_conceded", home_goals, played_on)

    return stats


def league_averages(matches, reference_day):
    """Calculate average home and away goals for each competition."""
    totals = {}
    all_home = []
    all_away = []

    for match in matches:
        if match.get("status") != "FINISHED":
            continue

        score = match.get("score", {}).get("fullTime", {})
        home_goals = score.get("home")
        away_goals = score.get("away")

        if home_goals is None or away_goals is None:
            continue

        code = match.get("competition", {}).get("code") or "UNKNOWN"
        bucket = totals.setdefault(code, {"home": [], "away": []})
        bucket["home"].append({"value": home_goals, "date": match_date(match)})
        bucket["away"].append({"value": away_goals, "date": match_date(match)})

        all_home.append({"value": home_goals, "date": match_date(match)})
        all_away.append({"value": away_goals, "date": match_date(match)})

    global_home = weighted_average(all_home, 1.4, reference_day)
    global_away = weighted_average(all_away, 1.1, reference_day)

    averages = {
        "ALL": {
            "home": global_home,
            "away": global_away,
        }
    }

    for code, values in totals.items():
        averages[code] = {
            "home": weighted_average(values["home"], global_home, reference_day),
            "away": weighted_average(values["away"], global_away, reference_day),
        }

    return averages


def blended_rate(specific, overall, fallback, reference_day):
    """
    Blend home/away-specific performance with overall team performance.
    This reduces extreme estimates when a team has only a few relevant games.
    """
    specific_count = len(specific)
    specific_mean = weighted_average(specific, fallback, reference_day)
    overall_mean = weighted_average(overall, fallback, reference_day)

    weight = specific_count / (specific_count + SHRINKAGE_MATCHES)
    return (specific_mean * weight) + (overall_mean * (1.0 - weight))


def clamp(value, low=0.55, high=1.80):
    return max(low, min(high, value))


def goal_probabilities(expected_goals):
    """Create a normalized probability distribution from 0 to MAX_GOALS."""
    values = [poisson(expected_goals, goals) for goals in range(MAX_GOALS + 1)]
    total = sum(values)

    if total <= 0:
        return [1.0] + [0.0] * MAX_GOALS

    return [value / total for value in values]


def analyse(match, stats, league_rates, reference_day):
    home = match.get("homeTeam", {}).get("name", "Home team")
    away = match.get("awayTeam", {}).get("name", "Away team")
    competition = match.get("competition", {}).get("code") or "UNKNOWN"

    competition_stats = stats["BY_COMPETITION"].get(competition, {})
    all_stats = stats["ALL"]

    home_comp = competition_stats.get(home, {})
    away_comp = competition_stats.get(away, {})
    home_all = all_stats.get(home, {})
    away_all = all_stats.get(away, {})

    rates = league_rates.get(competition, league_rates["ALL"])
    league_home = rates["home"]
    league_away = rates["away"]

    # Team attacking and defensive rates, stabilized with overall performance.
    home_attack_goals = blended_rate(
        home_comp.get("home_scored", []),
        home_all.get("scored", []),
        league_home,
        reference_day,
    )
    home_defence_conceded = blended_rate(
        home_comp.get("home_conceded", []),
        home_all.get("conceded", []),
        league_away,
        reference_day,
    )
    away_attack_goals = blended_rate(
        away_comp.get("away_scored", []),
        away_all.get("scored", []),
        league_away,
        reference_day,
    )
    away_defence_conceded = blended_rate(
        away_comp.get("away_conceded", []),
        away_all.get("conceded", []),
        league_home,
        reference_day,
    )

    home_attack_strength = clamp(home_attack_goals / max(league_home, 0.1))
    home_defence_weakness = clamp(home_defence_conceded / max(league_away, 0.1))
    away_attack_strength = clamp(away_attack_goals / max(league_away, 0.1))
    away_defence_weakness = clamp(away_defence_conceded / max(league_home, 0.1))

    # League scoring rates provide the baseline home advantage.
    home_xg = league_home * home_attack_strength * away_defence_weakness
    away_xg = league_away * away_attack_strength * home_defence_weakness

    home_xg = max(0.10, min(4.50, home_xg))
    away_xg = max(0.10, min(4.50, away_xg))

    home_probs = goal_probabilities(home_xg)
    away_probs = goal_probabilities(away_xg)

    score_grid = []
    home_win = draw = away_win = 0.0
    over_15 = over_25 = over_35 = 0.0
    under_15 = under_25 = under_35 = 0.0
    btts_yes = 0.0

    for home_goals, home_probability in enumerate(home_probs):
        for away_goals, away_probability in enumerate(away_probs):
            probability = home_probability * away_probability
            total_goals = home_goals + away_goals

            score_grid.append({
                "home": home_goals,
                "away": away_goals,
                "probability": probability,
            })

            if home_goals > away_goals:
                home_win += probability
            elif home_goals == away_goals:
                draw += probability
            else:
                away_win += probability

            if total_goals >= 2:
                over_15 += probability
            else:
                under_15 += probability

            if total_goals >= 3:
                over_25 += probability
            else:
                under_25 += probability

            if total_goals >= 4:
                over_35 += probability
            else:
                under_35 += probability

            if home_goals > 0 and away_goals > 0:
                btts_yes += probability

    btts_no = 1.0 - btts_yes
    double_chance_1x = home_win + draw
    double_chance_x2 = draw + away_win
    double_chance_12 = home_win + away_win

    top_scores = sorted(
        score_grid,
        key=lambda item: item["probability"],
        reverse=True,
    )[:3]

    correct_scores = [
        {
            "score": f'{item["home"]}-{item["away"]}',
            "probability": round(item["probability"] * 100, 1),
        }
        for item in top_scores
    ]

    outcome_probability = max(home_win, draw, away_win) * 100

    return {
        # These original keys are retained for website compatibility.
        "home_team": home,
        "away_team": away,
        "competition": match.get("competition", {}).get("name"),
        "date": match.get("utcDate"),
        "status": match.get("status"),
        "home_xg": round(home_xg, 2),
        "away_xg": round(away_xg, 2),
        "probabilities": {
            "home_win": round(home_win * 100, 1),
            "draw": round(draw * 100, 1),
            "away_win": round(away_win * 100, 1),
            "over_1_5": round(over_15 * 100, 1),
            "over_2_5": round(over_25 * 100, 1),
            "btts_yes": round(btts_yes * 100, 1),

            # Additional markets.
            "over_3_5": round(over_35 * 100, 1),
            "under_1_5": round(under_15 * 100, 1),
            "under_2_5": round(under_25 * 100, 1),
            "under_3_5": round(under_35 * 100, 1),
            "btts_no": round(btts_no * 100, 1),
            "double_chance_1x": round(double_chance_1x * 100, 1),
            "double_chance_x2": round(double_chance_x2 * 100, 1),
            "double_chance_12": round(double_chance_12 * 100, 1),
        },
        "correct_scores": correct_scores,
        "outcome_probability": round(outcome_probability, 1),
        "model_version": "2.0",
    }


def main():
    if not TOKEN:
        raise RuntimeError(
            "FOOTBALL_DATA_TOKEN secret is missing. "
            "Add it under GitHub repository Settings > Secrets and variables > Actions."
        )

    today = date.today()
    history_start = today - timedelta(days=HISTORY_DAYS)
    future_end = today + timedelta(days=FUTURE_DAYS)

    print("Downloading historical results...")
    history = fetch_matches(
        history_start.isoformat(),
        today.isoformat(),
    )

    print("Downloading upcoming fixtures...")
    fixtures = fetch_matches(
        today.isoformat(),
        future_end.isoformat(),
    )

    finished = [
        match for match in history
        if match.get("status") == "FINISHED"
    ]

    upcoming = [
        match for match in fixtures
        if match.get("status") in ("SCHEDULED", "TIMED")
    ]

    print(f"Finished matches downloaded: {len(finished)}")
    print(f"Upcoming fixtures downloaded: {len(upcoming)}")

    stats = team_statistics(finished)
    league_rates = league_averages(finished, today)

    predictions = [
        analyse(match, stats, league_rates, today)
        for match in upcoming
    ]

    # Rank fixtures by the strongest 1X2 outcome probability.
    predictions.sort(
        key=lambda item: (
            -item["outcome_probability"],
            item.get("date") or "",
        )
    )

    for rank, prediction in enumerate(predictions, start=1):
        prediction["prediction_rank"] = rank

    result = {
        "website": "AI Football Predictor",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "model": "Recency-weighted Poisson goals model",
        "model_version": "2.0",
        "matches_analysed": len(finished),
        "fixtures_count": len(predictions),
        "history_days": HISTORY_DAYS,
        "future_days": FUTURE_DAYS,
        "predictions": predictions,
        "notice": (
            "Probabilities are statistical estimates, not guarantees. "
            "The model has not been independently calibrated."
        ),
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = OUTPUT.with_suffix(".tmp")
    temporary_output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_output.replace(OUTPUT)

    print(f"Successfully saved {len(predictions)} predictions.")
    print(f"Output file: {OUTPUT}")


if __name__ == "__main__":
    main()
    

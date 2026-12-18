

import os
import json
import math
from datetime import date, timedelta, datetime, timezone
from pathlib import Path

import requests

API = "https://api.football-data.org/v4"
TOKEN = os.getenv("FOOTBALL_DATA_TOKEN")

# Competitions available on your API subscription
LEAGUES = "PL,PD,BL1,SA,FL1,CL"

BASE = Path(__file__).resolve().parent.parent
OUTPUT = BASE / "data" / "predictions.json"


def fetch_matches(start, end):
    response = requests.get(
        f"{API}/matches",
        headers={"X-Auth-Token": TOKEN},
        params={
            "competitions": LEAGUES,
            "dateFrom": start,
            "dateTo": end
        },
        timeout=30
    )
    response.raise_for_status()
    return response.json().get("matches", [])


def poisson(mean, goals):
    if mean <= 0:
        return 1.0 if goals == 0 else 0.0
    return math.exp(-mean) * mean**goals / math.factorial(goals)


def team_statistics(matches):
    stats = {}

    for match in matches:
        if match.get("status") != "FINISHED":
            continue

        home = match.get("homeTeam", {}).get("name")
        away = match.get("awayTeam", {}).get("name")
        score = match.get("score", {}).get("fullTime", {})
        hg, ag = score.get("home"), score.get("away")

        if not home or not away or hg is None or ag is None:
            continue

        for team in (home, away):
            if team not in stats:
                stats[team] = {
                    "scored": [], "conceded": [],
                    "home_scored": [], "home_conceded": [],
                    "away_scored": [], "away_conceded": []
                }

        stats[home]["scored"].append(hg)
        stats[home]["conceded"].append(ag)
        stats[home]["home_scored"].append(hg)
        stats[home]["home_conceded"].append(ag)

        stats[away]["scored"].append(ag)
        stats[away]["conceded"].append(hg)
        stats[away]["away_scored"].append(ag)
        stats[away]["away_conceded"].append(hg)

    return stats


def average(values, fallback):
    return sum(values) / len(values) if values else fallback


def analyse(match, stats, league_home, league_away):
    home = match["homeTeam"]["name"]
    away = match["awayTeam"]["name"]

    hs = stats.get(home, {})
    aws = stats.get(away, {})

    home_attack = average(hs.get("home_scored", []), league_home)
    home_defence = average(hs.get("home_conceded", []), league_away)

    away_attack = average(aws.get("away_scored", []), league_away)
    away_defence = average(aws.get("away_conceded", []), league_home)

    home_xg = max(0.15, min(4.5,
        (home_attack + away_defence) / 2))

    away_xg = max(0.15, min(4.5,
        (away_attack + home_defence) / 2))

    home_probs = [poisson(home_xg, i) for i in range(9)]
    away_probs = [poisson(away_xg, i) for i in range(9)]

    win = draw = loss = 0.0
    over15 = over25 = btts = 0.0

    for h in range(9):
        for a in range(9):
            p = home_probs[h] * away_probs[a]

            if h > a:
                win += p
            elif h == a:
                draw += p
            else:
                loss += p

            if h + a >= 2:
                over15 += p
            if h + a >= 3:
                over25 += p
            if h > 0 and a > 0:
                btts += p

    total = win + draw + loss
    fixture_date = match.get("utcDate")

    return {
        "home_team": home,
        "away_team": away,
        "competition": match.get("competition", {}).get("name"),
        "date": fixture_date,
        "status": match.get("status"),
        "home_xg": round(home_xg, 2),
        "away_xg": round(away_xg, 2),
        "probabilities": {
            "home_win": round(win / total * 100, 1),
            "draw": round(draw / total * 100, 1),
            "away_win": round(loss / total * 100, 1),
            "over_1_5": round(over15 * 100, 1),
            "over_2_5": round(over25 * 100, 1),
            "btts_yes": round(btts * 100, 1)
        }
    }


def main():
    if not TOKEN:
        raise RuntimeError("FOOTBALL_DATA_TOKEN secret is missing.")

    today = date.today()
    history_start = today - timedelta(days=180)
    future_end = today + timedelta(days=14)

    print("Downloading recent results...")
    history = fetch_matches(
        history_start.isoformat(), today.isoformat()
    )

    print("Downloading upcoming fixtures...")
    fixtures = fetch_matches(
        today.isoformat(), future_end.isoformat()
    )

    finished = [
        m for m in history
        if m.get("status") == "FINISHED"
    ]

    home_goals = []
    away_goals = []

    for m in finished:
        score = m.get("score", {}).get("fullTime", {})
        if score.get("home") is not None and score.get("away") is not None:
            home_goals.append(score["home"])
            away_goals.append(score["away"])

    league_home = average(home_goals, 1.4)
    league_away = average(away_goals, 1.1)

    stats = team_statistics(finished)

    upcoming = [
        m for m in fixtures
        if m.get("status") in ("SCHEDULED", "TIMED")
    ]

    predictions = [
        analyse(m, stats, league_home, league_away)
        for m in upcoming
    ]

    predictions.sort(key=lambda x: x["date"] or "")

    result = {
        "website": "AI Football Predictor",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "model": "Poisson goals model",
        "matches_analysed": len(finished),
        "fixtures_count": len(predictions),
        "predictions": predictions
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    print(f"Successfully saved {len(predictions)} predictions.")


if __name__ == "__main__":
    main()
      

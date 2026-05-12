from __future__ import annotations

import csv
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


TEAM_NAME = "Bory"
N_SIMULATIONS = 20000


@dataclass
class TeamStats:
    name: str
    played: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    goals_for: int = 0
    goals_against: int = 0
    points: int = 0

    @property
    def goal_diff(self) -> int:
        return self.goals_for - self.goals_against


def parse_score(value: str) -> tuple[int, int] | None:
    match = re.search(r"(\d+)\s*:\s*(\d+)", value or "")
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def match_key(match: dict[str, str]) -> str:
    return (
        match.get("match_number")
        or match.get("match_url")
        or f"{match.get('round')}|{match.get('home')}|{match.get('away')}|{match.get('date')}"
    )


def load_matches(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def clean(matches: list[dict[str, str]]) -> list[dict[str, str]]:
    out = []
    for m in matches:
        row = {k: (v or "").strip() for k, v in m.items()}
        score = row.get("score", "")
        if "nezah" in score.lower():
            continue
        out.append(row)
    return out


def dedupe(matches: list[dict[str, str]]) -> list[dict[str, str]]:
    seen = set()
    out = []
    for m in matches:
        k = match_key(m)
        if k in seen:
            continue
        seen.add(k)
        out.append(m)
    return out


def ensure(stats: dict[str, TeamStats], name: str) -> TeamStats:
    if name not in stats:
        stats[name] = TeamStats(name)
    return stats[name]


def apply(stats: dict[str, TeamStats], home: str, away: str, hg: int, ag: int) -> None:
    h = ensure(stats, home)
    a = ensure(stats, away)

    h.played += 1
    a.played += 1

    h.goals_for += hg
    h.goals_against += ag
    a.goals_for += ag
    a.goals_against += hg

    if hg > ag:
        h.wins += 1
        a.losses += 1
        h.points += 3
    elif hg < ag:
        a.wins += 1
        h.losses += 1
        a.points += 3
    else:
        h.draws += 1
        a.draws += 1
        h.points += 1
        a.points += 1


def build_stats(matches: list[dict[str, str]]) -> dict[str, TeamStats]:
    stats: dict[str, TeamStats] = {}
    seen = set()

    for m in matches:
        k = match_key(m)
        if k in seen:
            continue
        seen.add(k)

        home = m.get("home", "").strip()
        away = m.get("away", "").strip()
        score = parse_score(m.get("score", ""))

        if not home or not away or not score:
            continue

        apply(stats, home, away, score[0], score[1])

    return stats


# ---------------- REALISTIC PREDICTION ----------------

def strength(team: TeamStats | None) -> float:
    if not team:
        return 0.0
    return team.points * 1.0 + team.goal_diff * 0.5


def predict_score(home_s: float, away_s: float) -> tuple[int, int]:
    diff = home_s - away_s
    if diff > 1:
        return 2, 0
    if diff > 0.2:
        return 2, 1
    if diff > -0.2:
        return 1, 1
    if diff > -1:
        return 1, 2
    return 0, 2


def realistic_predict(
    matches: list[dict[str, str]], stats: dict[str, TeamStats]
) -> dict[str, str]:
    preds: dict[str, str] = {}

    for m in matches:
        if parse_score(m.get("score", "")):
            continue

        home = m.get("home", "").strip()
        away = m.get("away", "").strip()

        hs = strength(stats.get(home))
        as_ = strength(stats.get(away))

        hg, ag = predict_score(hs, as_)
        preds[match_key(m)] = f"{hg}:{ag}"

    return preds


# ---------------- MONTE CARLO ----------------

def poisson(lmbda: float) -> int:
    # simple Poisson via exponential gaps
    L = pow(2.718281828, -lmbda)
    k = 0
    p = 1.0
    while p > L:
        k += 1
        p *= random.random()
    return k - 1


def simulate_match(hs: float, as_: float) -> tuple[int, int]:
    base = 1.2
    hg = poisson(max(0.2, base + hs * 0.05))
    ag = poisson(max(0.2, base + as_ * 0.05))
    return hg, ag


def monte_carlo(
    matches: list[dict[str, str]],
    base_stats: dict[str, TeamStats],
    team: str,
    n: int = N_SIMULATIONS,
) -> list[int]:
    results = []

    for _ in range(n):
        stats = {k: TeamStats(**vars(v)) for k, v in base_stats.items()}

        for m in matches:
            if parse_score(m.get("score", "")):
                continue

            home = m.get("home", "").strip()
            away = m.get("away", "").strip()

            hs = strength(stats.get(home))
            as_ = strength(stats.get(away))

            hg, ag = simulate_match(hs, as_)
            apply(stats, home, away, hg, ag)

        table = sorted(stats.values(), key=lambda t: (t.points, t.goal_diff, t.goals_for), reverse=True)
        rank = next((i for i, t in enumerate(table, 1) if t.name == team), len(table))
        results.append(rank)

    return results


# ---------------- OUTPUT ----------------

def write_matches(path: Path, matches: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not matches:
        return

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(matches[0].keys()))
        writer.writeheader()
        writer.writerows(matches)


def write_table(path: Path, stats: dict[str, TeamStats]) -> None:
    rows = sorted(stats.values(), key=lambda t: (t.points, t.goal_diff, t.goals_for, t.name), reverse=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rank","team","played","wins","draws","losses","goals_for","goals_against","goal_diff","points"])
        for i, t in enumerate(rows, 1):
            writer.writerow([i,t.name,t.played,t.wins,t.draws,t.losses,t.goals_for,t.goals_against,t.goal_diff,t.points])


def main() -> None:
    path = Path("data/matches.csv")
    matches = dedupe(clean(load_matches(path)))

    base_stats = build_stats(matches)

    # realistic single prediction
    realistic = realistic_predict(matches, base_stats)

    realistic_matches = []
    for m in matches:
        k = match_key(m)
        if not parse_score(m.get("score", "")) and k in realistic:
            m = {**m, "score": realistic[k]}
        realistic_matches.append(m)

    write_matches(Path("data/realistic_case_matches.csv"), realistic_matches)

    # realistic table
    realistic_stats = build_stats(realistic_matches)
    write_table(Path("data/realistic_case_table.csv"), realistic_stats)

    # monte carlo
    ranks = monte_carlo(matches, base_stats, TEAM_NAME)

    avg_rank = sum(ranks) / len(ranks)
    best = min(ranks)
    worst = max(ranks)

    with Path("data/monte_carlo_summary.txt").open("w", encoding="utf-8") as f:
        f.write(f"Team: {TEAM_NAME}\n")
        f.write(f"Simulations: {N_SIMULATIONS}\n")
        f.write(f"Avg rank: {avg_rank:.2f}\n")
        f.write(f"Best rank: {best}\n")
        f.write(f"Worst rank: {worst}\n")


if __name__ == "__main__":
    main()

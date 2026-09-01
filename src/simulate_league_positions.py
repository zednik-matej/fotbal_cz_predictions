from pathlib import Path
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Skript je ve složce src/, data jsou vedle ní ve složce data/
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

MATCHES_PATH = DATA_DIR / "matches.csv"

OUTPUT_CSV = DATA_DIR / "final_position_probabilities.csv"
OUTPUT_PNG = DATA_DIR / "final_position_probabilities_heatmap.png"
OUTPUT_MATCH_PROBS_CSV = DATA_DIR / "match_outcome_probabilities.csv"
OUTPUT_MATCH_PROBS_PNG = DATA_DIR / "match_outcome_probabilities.png"

N_SIMULATIONS = 50_000
RANDOM_SEED = 42

HOME_ADVANTAGE = 1.12
MAX_GOALS = 10
DECIMALS = 2
MIN_LABEL_PROB = 0.01


def parse_score(value):
    if pd.isna(value):
        return None

    text = str(value).strip().lower()
    if not text or "nezahájeno" in text:
        return None

    try:
        home, away = text.split(":")
        return int(home), int(away)
    except ValueError:
        return None


def build_table_from_matches(matches):
    teams = sorted(set(matches["home"]) | set(matches["away"]))
    table = {
        team: {"played": 0, "points": 0, "gf": 0, "ga": 0}
        for team in teams
    }

    for _, row in matches.iterrows():
        score = parse_score(row.get("score"))
        if score is None:
            continue

        home = row["home"]
        away = row["away"]
        hg, ag = score

        add_result(table, home, away, hg, ag)

    return table


def build_strengths(current_table):
    teams = list(current_table)

    total_gf = sum(current_table[t]["gf"] for t in teams)
    total_played = sum(current_table[t]["played"] for t in teams)

    league_goals_per_team_match = total_gf / max(total_played, 1)

    strength = {}

    for team in teams:
        played = max(current_table[team]["played"], 1)

        gf_per_match = current_table[team]["gf"] / played
        ga_per_match = current_table[team]["ga"] / played

        strength[team] = {
            "attack": gf_per_match / league_goals_per_team_match,
            "defence": ga_per_match / league_goals_per_team_match,
        }

    return strength, league_goals_per_team_match


def expected_goals(home, away, strength, league_avg):
    home_xg = (
        league_avg
        * strength[home]["attack"]
        * strength[away]["defence"]
        * HOME_ADVANTAGE
    )

    away_xg = (
        league_avg
        * strength[away]["attack"]
        * strength[home]["defence"]
        / HOME_ADVANTAGE
    )

    return max(home_xg, 0.05), max(away_xg, 0.05)


def poisson_pmf(lam, max_goals=MAX_GOALS):
    ks = np.arange(0, max_goals + 1)
    factorials = np.array([math.factorial(int(k)) for k in ks], dtype=float)
    pmf = np.exp(-lam) * np.power(lam, ks) / factorials
    pmf = pmf / pmf.sum()
    return pmf


def outcome_probabilities(home, away, strength, league_avg):
    hxg, axg = expected_goals(home, away, strength, league_avg)
    home_pmf = poisson_pmf(hxg)
    away_pmf = poisson_pmf(axg)

    win = 0.0
    draw = 0.0
    loss = 0.0

    for i, p_h in enumerate(home_pmf):
        for j, p_a in enumerate(away_pmf):
            p = p_h * p_a
            if i > j:
                win += p
            elif i == j:
                draw += p
            else:
                loss += p

    total = win + draw + loss
    return win / total, draw / total, loss / total


def add_result(table, home, away, hg, ag):
    table[home]["played"] += 1
    table[away]["played"] += 1

    table[home]["gf"] += hg
    table[home]["ga"] += ag
    table[away]["gf"] += ag
    table[away]["ga"] += hg

    if hg > ag:
        table[home]["points"] += 3
    elif hg < ag:
        table[away]["points"] += 3
    else:
        table[home]["points"] += 1
        table[away]["points"] += 1


def rank_teams(table):
    return sorted(
        table.keys(),
        key=lambda t: (
            table[t]["points"],
            table[t]["gf"] - table[t]["ga"],
            table[t]["gf"],
            t,
        ),
        reverse=True,
    )


def simulate(matches_csv=MATCHES_PATH, n=N_SIMULATIONS):
    rng = np.random.default_rng(RANDOM_SEED)

    matches = pd.read_csv(matches_csv)
    base_table = build_table_from_matches(matches)
    teams = list(base_table.keys())
    team_count = len(teams)

    strength, league_avg = build_strengths(base_table)

    remaining = matches[
        matches["score"].isna()
        | (matches["score"].astype(str).str.strip() == "")
        | (matches["score"].astype(str).str.lower().str.contains("nezahájeno"))
    ][["home", "away"]].reset_index(drop=True)

    position_counts = pd.DataFrame(
        0,
        index=teams,
        columns=range(1, team_count + 1),
        dtype=np.int64,
    )

    for _ in range(n):
        table = {team: values.copy() for team, values in base_table.items()}

        for _, match in remaining.iterrows():
            home = match["home"]
            away = match["away"]

            hxg, axg = expected_goals(home, away, strength, league_avg)

            hg = min(rng.poisson(hxg), MAX_GOALS)
            ag = min(rng.poisson(axg), MAX_GOALS)

            add_result(table, home, away, int(hg), int(ag))

        ordered = rank_teams(table)

        for pos, team in enumerate(ordered, start=1):
            position_counts.loc[team, pos] += 1

    probability_values = np.round(
        position_counts.to_numpy(dtype=float) / n * 100,
        DECIMALS,
    )

    probabilities = pd.DataFrame(
        probability_values,
        index=teams,
        columns=range(1, team_count + 1),
    )

    current_order = rank_teams(base_table)
    probabilities = probabilities.loc[current_order]

    probabilities.insert(
        0,
        "PTS",
        [base_table[t]["points"] for t in probabilities.index],
    )
    probabilities.insert(
        0,
        "GP",
        [base_table[t]["played"] for t in probabilities.index],
    )
    probabilities.insert(
        0,
        "CURRENT_POS",
        list(range(1, team_count + 1)),
    )

    return probabilities


def build_match_probabilities(matches_csv=MATCHES_PATH):
    matches = pd.read_csv(matches_csv)
    base_table = build_table_from_matches(matches)
    strength, league_avg = build_strengths(base_table)

    remaining = matches[
        matches["score"].isna()
        | (matches["score"].astype(str).str.strip() == "")
        | (matches["score"].astype(str).str.lower().str.contains("nezahájeno"))
    ].copy()

    rows = []
    for _, match in remaining.iterrows():
        home = match["home"]
        away = match["away"]
        win, draw, loss = outcome_probabilities(home, away, strength, league_avg)
        rows.append(
            {
                "home": home,
                "away": away,
                "home_win": round(win * 100, DECIMALS),
                "draw": round(draw * 100, DECIMALS),
                "away_win": round(loss * 100, DECIMALS),
            }
        )

    return pd.DataFrame(rows)


def plot_match_probabilities(probabilities, output_png=OUTPUT_MATCH_PROBS_PNG):
    if probabilities.empty:
        return

    labels = [f"{row.home} vs {row.away}" for row in probabilities.itertuples()]
    y = np.arange(len(labels))

    home_win = probabilities["home_win"].to_numpy()
    draw = probabilities["draw"].to_numpy()
    away_win = probabilities["away_win"].to_numpy()

    fig_height = max(7, len(labels) * 0.35)
    fig, ax = plt.subplots(figsize=(12, fig_height))

    ax.barh(y, home_win, label="Domácí", color="#d62728")
    ax.barh(y, draw, left=home_win, label="Remíza", color="#ff7f0e")
    ax.barh(y, away_win, left=home_win + draw, label="Hosté", color="#1f77b4")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Pravděpodobnost (%)")
    ax.set_title("Pravděpodobnosti výsledků zbývajících zápasů")
    ax.set_xlim(0, 100)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(output_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(probabilities, output_png=OUTPUT_PNG):
    position_cols = [
        c for c in probabilities.columns
        if isinstance(c, int) or str(c).isdigit()
    ]

    matrix = probabilities[position_cols].astype(float)

    labels = [
        f"{team}  |  {int(probabilities.loc[team, 'GP'])}z  {int(probabilities.loc[team, 'PTS'])}b"
        for team in probabilities.index
    ]

    fig_width = max(12, len(position_cols) * 0.75)
    fig_height = max(7, len(matrix.index) * 0.42)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    im = ax.imshow(
        matrix.values,
        aspect="auto",
        cmap="Reds",
        vmin=0,
        vmax=100,
    )

    ax.set_title(
        "Simulované pravděpodobnosti konečného umístění",
        fontsize=16,
        fontweight="bold",
        pad=16,
    )

    ax.set_xlabel("Konečná pozice")
    ax.set_ylabel("Tým | zápasy body")

    ax.set_xticks(np.arange(len(position_cols)))
    ax.set_xticklabels(position_cols)

    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix.iat[i, j]

            if value >= MIN_LABEL_PROB:
                text_color = "white" if value >= 45 else "black"

                ax.text(
                    j,
                    i,
                    f"{value:.{DECIMALS}f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=text_color,
                    fontweight="bold" if value >= 45 else "normal",
                )

    ax.set_xticks(np.arange(-0.5, len(position_cols), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(matrix.index), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Pravděpodobnost (%)")

    fig.tight_layout()
    fig.savefig(output_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    probabilities = simulate()

    print(probabilities.to_string())

    probabilities.to_csv(OUTPUT_CSV, encoding="utf-8-sig")
    plot_heatmap(probabilities, OUTPUT_PNG)

    match_probs = build_match_probabilities()
    match_probs.to_csv(OUTPUT_MATCH_PROBS_CSV, index=False, encoding="utf-8-sig")
    plot_match_probabilities(match_probs, OUTPUT_MATCH_PROBS_PNG)

    print(f"\nSaved: {OUTPUT_CSV}")
    print(f"Saved: {OUTPUT_PNG}")
    print(f"Saved: {OUTPUT_MATCH_PROBS_CSV}")
    print(f"Saved: {OUTPUT_MATCH_PROBS_PNG}")


main()
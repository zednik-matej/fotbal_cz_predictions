from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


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


def load_all_matches(path: Path) -> list[dict[str, str]]:
	with path.open("r", encoding="utf-8") as handle:
		return list(csv.DictReader(handle))


def clean_matches(matches: list[dict[str, str]]) -> list[dict[str, str]]:
	cleaned: list[dict[str, str]] = []
	for row in matches:
		cleaned_row = {key: (value or "").strip() for key, value in row.items()}
		score = cleaned_row.get("score", "")
		if "nezahájeno" in score.lower():
			continue
		cleaned.append(cleaned_row)
	return cleaned


def dedupe_by_match_number(matches: list[dict[str, str]]) -> list[dict[str, str]]:
	seen_numbers: set[str] = set()
	seen_fallback: set[str] = set()
	unique: list[dict[str, str]] = []
	for match in matches:
		number = match.get("match_number", "")
		if number:
			if number in seen_numbers:
				continue
			seen_numbers.add(number)
			unique.append(match)
			continue
		key = match_key(match)
		if key in seen_fallback:
			continue
		seen_fallback.add(key)
		unique.append(match)
	return unique


def dedupe_by_pair_limit(matches: list[dict[str, str]], limit: int = 2) -> list[dict[str, str]]:
	pairs: dict[frozenset[str], list[dict[str, str]]] = {}
	kept: list[dict[str, str]] = []
	for match in matches:
		home = match.get("home", "")
		away = match.get("away", "")
		if not home or not away:
			kept.append(match)
			continue
		key = frozenset({home, away})
		pairs.setdefault(key, []).append(match)

	for items in pairs.values():
		items.sort(
			key=lambda m: (
				0 if parse_score(m.get("score", "")) else 1,
				m.get("date", ""),
			)
		)
		kept.extend(items[:limit])
	return kept


def apply_result(stats: dict[str, TeamStats], home: str, away: str, home_goals: int, away_goals: int) -> None:
	home_team = stats.setdefault(home, TeamStats(home))
	away_team = stats.setdefault(away, TeamStats(away))
	home_team.played += 1
	away_team.played += 1
	home_team.goals_for += home_goals
	home_team.goals_against += away_goals
	away_team.goals_for += away_goals
	away_team.goals_against += home_goals
	if home_goals > away_goals:
		home_team.wins += 1
		away_team.losses += 1
		home_team.points += 3
	elif home_goals < away_goals:
		away_team.wins += 1
		home_team.losses += 1
		away_team.points += 3
	else:
		home_team.draws += 1
		away_team.draws += 1
		home_team.points += 1
		away_team.points += 1


def build_standings(matches: Iterable[dict[str, str]]) -> dict[str, TeamStats]:
	stats: dict[str, TeamStats] = {}
	seen: set[str] = set()
	for match in matches:
		key = match_key(match)
		if key in seen:
			continue
		seen.add(key)
		home = match.get("home", "").strip()
		away = match.get("away", "").strip()
		if not home or not away:
			continue
		score = parse_score(match.get("score", ""))
		if not score:
			continue
		home_goals, away_goals = score
		apply_result(stats, home, away, home_goals, away_goals)
	return stats


def predict_same_results(matches: list[dict[str, str]]) -> list[dict[str, str]]:
	last_result: dict[frozenset[str], tuple[str, str, int, int]] = {}
	for match in matches:
		home = match.get("home", "").strip()
		away = match.get("away", "").strip()
		if not home or not away:
			continue
		score = parse_score(match.get("score", ""))
		if not score:
			continue
		home_goals, away_goals = score
		last_result[frozenset({home, away})] = (home, away, home_goals, away_goals)

	predicted = []
	for match in matches:
		score = parse_score(match.get("score", ""))
		if score:
			predicted.append(match)
			continue
		home = match.get("home", "").strip()
		away = match.get("away", "").strip()
		pair_key = frozenset({home, away})
		if home and away and pair_key in last_result:
			last_home, last_away, last_home_goals, last_away_goals = last_result[pair_key]
			if home == last_home and away == last_away:
				match["score"] = f"{last_home_goals}:{last_away_goals}"
			elif home == last_away and away == last_home:
				match["score"] = f"{last_away_goals}:{last_home_goals}"
		predicted.append(match)
	return predicted


def write_table(path: Path, stats: dict[str, TeamStats]) -> None:
	rows = sorted(stats.values(), key=lambda t: (t.points, t.goal_diff, t.goals_for, t.name), reverse=True)
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", newline="", encoding="utf-8") as handle:
		writer = csv.writer(handle)
		writer.writerow(
			[
				"rank",
				"team",
				"played",
				"wins",
				"draws",
				"losses",
				"goals_for",
				"goals_against",
				"goal_diff",
				"points",
			]
		)
		for index, team in enumerate(rows, start=1):
			writer.writerow(
				[
					index,
					team.name,
					team.played,
					team.wins,
					team.draws,
					team.losses,
					team.goals_for,
					team.goals_against,
					team.goal_diff,
					team.points,
				]
			)


def write_matches(path: Path, matches: list[dict[str, str]]) -> None:
	if not matches:
		return
	unique_matches = dedupe_by_pair_limit(dedupe_by_match_number(matches))
	path.parent.mkdir(parents=True, exist_ok=True)
	fieldnames = list(unique_matches[0].keys())
	with path.open("w", newline="", encoding="utf-8") as handle:
		writer = csv.DictWriter(handle, fieldnames=fieldnames)
		writer.writeheader()
		writer.writerows(unique_matches)


def main() -> int:
	matches_path = Path("data/matches.csv")
	out_matches = Path("data/same_case_matches.csv")
	out_table = Path("data/same_case_table.csv")

	all_matches = load_all_matches(matches_path)
	all_matches = clean_matches(all_matches)
	all_matches = dedupe_by_match_number(all_matches)
	all_matches = dedupe_by_pair_limit(all_matches)
	predicted_matches = predict_same_results(all_matches)
	stats = build_standings(predicted_matches)

	write_matches(out_matches, predicted_matches)
	write_table(out_table, stats)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())

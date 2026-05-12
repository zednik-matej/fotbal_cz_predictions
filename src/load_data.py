from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

try:
	from bs4 import BeautifulSoup  # type: ignore
except Exception as exc:  # pragma: no cover
	raise SystemExit("Missing dependency: beautifulsoup4. Please install requirements.txt.") from exc


@dataclass
class Table:
	headers: list[str]
	rows: list[list[str]]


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


def clean_text(value: str) -> str:
	return " ".join(value.replace("\xa0", " ").split()).strip()


def parse_score(value: str) -> tuple[int, int] | None:
	match = re.search(r"(\d+)\s*:\s*(\d+)", value or "")
	if not match:
		return None
	return int(match.group(1)), int(match.group(2))


def parse_tables(html: str) -> list[Table]:
	soup = BeautifulSoup(html, "lxml")
	tables: list[Table] = []
	for table in soup.find_all("table"):
		header_cells = [clean_text(th.get_text(" ")) for th in table.find_all("th")]
		rows: list[list[str]] = []
		for tr in table.find_all("tr"):
			cells = [clean_text(td.get_text(" ")) for td in tr.find_all(["td", "th"])]
			if cells:
				rows.append(cells)
		if header_cells and rows:
			tables.append(Table(headers=header_cells, rows=rows))
	return tables


def score_headers(headers: Iterable[str], keywords: set[str]) -> int:
	text = " ".join(headers).lower()
	return sum(1 for key in keywords if key in text)


def pick_table(tables: list[Table], keywords: set[str]) -> Table | None:
	best: tuple[int, int, Table] | None = None
	for table in tables:
		score = score_headers(table.headers, keywords)
		if score == 0:
			continue
		size = len(table.rows)
		candidate = (score, size, table)
		if best is None or candidate > best:
			best = candidate
	return best[2] if best else None


def extract_json_candidates(html: str) -> list[Any]:
	soup = BeautifulSoup(html, "lxml")
	candidates: list[Any] = []
	next_script = soup.find("script", id="__NEXT_DATA__")
	if next_script and next_script.string:
		try:
			candidates.append(json.loads(next_script.string))
		except json.JSONDecodeError:
			pass

	for script in soup.find_all("script", type="application/ld+json"):
		if script.string:
			try:
				candidates.append(json.loads(script.string))
			except json.JSONDecodeError:
				continue

	nuxt_match = re.search(r"__NUXT__\s*=\s*(\{.*\});", html, re.DOTALL)
	if nuxt_match:
		try:
			candidates.append(json.loads(nuxt_match.group(1)))
		except json.JSONDecodeError:
			pass
	return candidates


def walk_json(obj: Any) -> Iterable[Any]:
	stack = [obj]
	while stack:
		current = stack.pop()
		yield current
		if isinstance(current, dict):
			stack.extend(current.values())
		elif isinstance(current, list):
			stack.extend(current)


def find_list_of_dicts(obj: Any) -> list[list[dict[str, Any]]]:
	lists: list[list[dict[str, Any]]] = []
	for item in walk_json(obj):
		if isinstance(item, list) and item:
			if all(isinstance(elem, dict) for elem in item):
				lists.append(item)
	return lists


def choose_match_list(candidates: list[list[dict[str, Any]]]) -> list[dict[str, Any]] | None:
	match_keys = {"home", "away", "homeTeam", "awayTeam", "home_name", "away_name"}
	score_keys = {"score", "result", "homeScore", "awayScore", "goalsHome", "goalsAway"}
	date_keys = {"date", "start", "kickoff", "datetime", "matchDate"}
	best: tuple[int, int, list[dict[str, Any]]] | None = None
	for item in candidates:
		keys = set().union(*(elem.keys() for elem in item))
		score = sum(1 for key in match_keys if key in keys) + sum(
			1 for key in score_keys if key in keys
		) + sum(1 for key in date_keys if key in keys)
		if score == 0:
			continue
		candidate = (score, len(item), item)
		if best is None or candidate > best:
			best = candidate
	return best[2] if best else None


def choose_standing_list(candidates: list[list[dict[str, Any]]]) -> list[dict[str, Any]] | None:
	keys_interest = {"team", "teamName", "name", "points", "pts", "position"}
	best: tuple[int, int, list[dict[str, Any]]] | None = None
	for item in candidates:
		keys = set().union(*(elem.keys() for elem in item))
		score = sum(1 for key in keys_interest if key in keys)
		if score == 0:
			continue
		candidate = (score, len(item), item)
		if best is None or candidate > best:
			best = candidate
	return best[2] if best else None


def list_of_dicts_to_rows(data: list[dict[str, Any]]) -> tuple[list[str], list[list[str]]]:
	headers: list[str] = sorted({key for item in data for key in item.keys()})
	rows: list[list[str]] = []
	for item in data:
		row: list[str] = []
		for header in headers:
			value = item.get(header, "")
			if isinstance(value, (dict, list)):
				value = json.dumps(value, ensure_ascii=False)
			row.append(clean_text(str(value)))
		rows.append(row)
	return headers, rows


def extract_label_value(item: Any) -> tuple[str, str]:
	strong = item.find("strong") if hasattr(item, "find") else None
	label = clean_text(strong.get_text(" ")) if strong else ""
	if label.endswith(":"):
		label = label[:-1].strip()
	value = clean_text(item.get_text(" ").replace(label, "")) if hasattr(item, "get_text") else ""
	return label, value


def parse_match_rounds(html: str) -> tuple[list[str], list[list[str]]]:
	soup = BeautifulSoup(html, "lxml")
	rows: list[list[str]] = []
	base_url = "https://www.fotbal.cz"
	sections = soup.select("section.js-matchRoundSection")
	if not sections:
		sections = [soup]
	for section in sections:
		round_title = ""
		round_heading = section.find("h2")
		if round_heading:
			round_title = clean_text(round_heading.get_text(" "))
		for match in section.select("li.MatchRound"):
			match_link = match.select_one("a.MatchRound-match")
			match_url = ""
			if match_link and match_link.has_attr("href"):
				match_url = match_link["href"]
				if match_url.startswith("/"):
					match_url = f"{base_url}{match_url}"
			team_spans = match.select("a.MatchRound-match ul li span.H7")
			home = clean_text(team_spans[0].get_text(" ")) if len(team_spans) > 0 else ""
			away = clean_text(team_spans[1].get_text(" ")) if len(team_spans) > 1 else ""
			score_node = match.select_one("a.MatchRound-match strong")
			score = clean_text(score_node.get_text(" ")) if score_node else ""

			meta: dict[str, str] = {}
			for item in match.select("ul.MatchRound-meta li"):
				label, value = extract_label_value(item)
				if label:
					meta[label] = value

			details: dict[str, str] = {}
			for item in match.select("ul.MatchRound-details li"):
				label, value = extract_label_value(item)
				if label:
					details[label] = value

			rows.append(
				[
					round_title,
					home,
					away,
					score,
					meta.get("Datum", ""),
					meta.get("Číslo utkání", ""),
					details.get("Rozhodčí", ""),
					details.get("Hřiště", ""),
					details.get("Diváků", ""),
					match_url,
				]
			)

	headers = [
		"round",
		"home",
		"away",
		"score",
		"date",
		"match_number",
		"referees",
		"field",
		"spectators",
		"match_url",
	]
	return headers, rows


def write_csv(path: Path, headers: list[str], rows: list[list[str]]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", newline="", encoding="utf-8") as handle:
		writer = csv.writer(handle)
		writer.writerow(headers)
		writer.writerows(rows)


def build_standings_from_matches(rows: list[list[str]]) -> list[list[str]]:
	stats: dict[str, TeamStats] = {}
	seen: set[str] = set()
	for row in rows:
		if len(row) < 10:
			continue
		round_name, home, away, score, _, match_number, _, _, _, match_url = row
		key = match_number or match_url or f"{round_name}|{home}|{away}"
		if key in seen:
			continue
		seen.add(key)
		score_parsed = parse_score(score)
		if not score_parsed:
			continue
		home_goals, away_goals = score_parsed
		home_stats = stats.setdefault(home, TeamStats(home))
		away_stats = stats.setdefault(away, TeamStats(away))
		home_stats.played += 1
		away_stats.played += 1
		home_stats.goals_for += home_goals
		home_stats.goals_against += away_goals
		away_stats.goals_for += away_goals
		away_stats.goals_against += home_goals
		if home_goals > away_goals:
			home_stats.wins += 1
			away_stats.losses += 1
			home_stats.points += 3
		elif home_goals < away_goals:
			away_stats.wins += 1
			home_stats.losses += 1
			away_stats.points += 3
		else:
			home_stats.draws += 1
			away_stats.draws += 1
			home_stats.points += 1
			away_stats.points += 1

	def sort_key(item: TeamStats) -> tuple[int, int, int, str]:
		return (item.points, item.goal_diff, item.goals_for, item.name)

	rows_out: list[list[str]] = []
	for idx, team in enumerate(sorted(stats.values(), key=sort_key, reverse=True), start=1):
		score = f"{team.goals_for}:{team.goals_against}"
		rows_out.append(
			[
				f"{idx}.",
				team.name,
				str(team.played),
				str(team.wins),
				str(team.draws),
				str(team.losses),
				score,
				str(team.goal_diff),
				str(team.points),
			]
		)
	return rows_out


def export_matches(html: str, output_path: Path) -> bool:
	match_keywords = {"datum", "čas", "domácí", "hosté", "výsledek", "kolo", "utkání", "zápas"}
	tables = parse_tables(html)
	table = pick_table(tables, match_keywords)
	if table:
		write_csv(output_path, table.headers, table.rows[1:])
		return True

	headers, rows = parse_match_rounds(html)
	if rows:
		write_csv(output_path, headers, rows)
		return True

	for candidate in extract_json_candidates(html):
		lists = find_list_of_dicts(candidate)
		matches = choose_match_list(lists)
		if matches:
			headers, rows = list_of_dicts_to_rows(matches)
			write_csv(output_path, headers, rows)
			return True
	return False


def export_standings(html: str, output_path: Path) -> bool:
	standings_keywords = {"tým", "body", "b", "skóre", "pořadí", "místo", "z", "v", "r", "p"}
	tables = parse_tables(html)
	table = pick_table(tables, standings_keywords)
	if table:
		write_csv(output_path, table.headers, table.rows[1:])
		return True

	for candidate in extract_json_candidates(html):
		lists = find_list_of_dicts(candidate)
		standings = choose_standing_list(lists)
		if standings:
			headers, rows = list_of_dicts_to_rows(standings)
			write_csv(output_path, headers, rows)
			return True
	return False


def main() -> int:
	parser = argparse.ArgumentParser(description="Load matches HTML and build matches/standings CSV.")
	parser.add_argument("--matches-html", default="data/matches.html")
	parser.add_argument("--out-matches", default="data/matches.csv")
	parser.add_argument("--out-standings", default="data/standings.csv")
	args = parser.parse_args()

	matches_html = Path(args.matches_html).read_text(encoding="utf-8")

	matches_ok = export_matches(matches_html, Path(args.out_matches))
	if not matches_ok:
		print("Nepodařilo se najít tabulku zápasů v HTML/JSON.", file=sys.stderr)
		return 1

	match_headers, match_rows = parse_match_rounds(matches_html)
	standings_headers = ["#", "Klub", "Z", "V", "R", "P", "Skóre", "Rozdíl", "B"]
	standings_rows = build_standings_from_matches(match_rows)
	write_csv(Path(args.out_standings), standings_headers, standings_rows)

	return 0


if __name__ == "__main__":
	raise SystemExit(main())

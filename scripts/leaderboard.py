"""The scoring and storage behind the class leaderboard. Standard library only.

Teams upload a predictions file (what auto_eval.py writes). The instructor's computer holds the answer key, scores
the file with score.py, and keeps every submission in a small SQLite file. The page (leaderboard_app.py) shows
each team's best score and how many points it is above the untuned baseline.

Instructor commands (run from the pack folder):

    python tools\\leaderboard.py add-team "Team Tiger"      makes a team and prints its secret code (give it to the team)
    python tools\\leaderboard.py list-teams                 teams with their codes
    python tools\\leaderboard.py standings                  the table in the terminal
    python tools\\leaderboard.py export-questions q.jsonl   the test messages WITHOUT the answers, to give to the teams
    python tools\\leaderboard.py reset --yes                delete all submissions (teams stay)

Settings (environment variables, all optional):
    LEADERBOARD_DIR              where the database, the teams and the saved submissions live (default: tools\\leaderboard_data)
    LEADERBOARD_GOLD             the answer key (default: data\\test_raw.jsonl)
    LEADERBOARD_BASELINE         predictions of the untuned model (default: instructor\\baseline_predictions_llama3.1-8b.jsonl)
    LEADERBOARD_MAX_SUBMISSIONS  how many times a team may submit (default: 5)

The headline score is "all three fields correct" (exact_match in score.py). A team's score is its BEST submission.
"""
import argparse, collections, datetime as dt, hmac, json, os, pathlib, re, secrets, sqlite3, sys, time

import score as scorer

HERE = pathlib.Path(__file__).resolve().parent
PACK = HERE.parent
DEFAULT_GOLD = PACK / "data" / "test_raw.jsonl"
DEFAULT_BASELINE = PACK / "instructor" / "baseline_predictions_llama3.1-8b.jsonl"
DEFAULT_FOLDER = HERE / "leaderboard_data"
CODE_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"          # no 0/o, 1/l/i: a code read aloud is easy to type


class SubmitError(ValueError):
    """A problem the team can fix. The message is written for them to read."""


def parse_predictions(text):
    """Read a predictions file: one JSON object per line with "id" and "output"."""
    rows, seen = [], set()
    for n, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            raise SubmitError(f"Line {n} is not valid JSON. Each line must look like {{\"id\": \"X001\", \"output\": \"...\"}}.") from None
        if not isinstance(obj, dict) or "id" not in obj or "output" not in obj:
            raise SubmitError(f'Line {n} needs the keys "id" and "output".')
        cid = str(obj["id"])
        if cid in seen:
            raise SubmitError(f"The id {cid} appears twice (line {n}).")
        seen.add(cid)
        out = obj["output"]
        rows.append({"id": cid, "output": out if isinstance(out, str) else json.dumps(out)})
    if not rows:
        raise SubmitError("The file has no predictions.")
    return rows


def summarise(scored):
    s = scored["summary"]["all"]
    hard = scored["summary"].get("hard")
    return {"exact": s["exact_match"], "category": s["category_acc"], "urgency": s["urgency_acc"],
            "needs_human": s["needs_human_acc"], "recall": s["needs_human_recall"], "json_only": s["json_only"],
            "hard_exact": hard["exact_match"] if hard and hard["n"] != s["n"] else None, "n": s["n"]}


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "team"


class Board:
    def __init__(self, folder=None, gold=None, baseline=None, max_submissions=None):
        self.folder = pathlib.Path(folder or os.environ.get("LEADERBOARD_DIR") or DEFAULT_FOLDER)
        self.gold_path = pathlib.Path(gold or os.environ.get("LEADERBOARD_GOLD") or DEFAULT_GOLD)
        baseline = baseline or os.environ.get("LEADERBOARD_BASELINE") or DEFAULT_BASELINE
        cap = max_submissions if max_submissions is not None else os.environ.get("LEADERBOARD_MAX_SUBMISSIONS", 5)
        self.max_submissions = int(cap)
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "submissions").mkdir(exist_ok=True)
        self.gold = scorer.load(self.gold_path)
        self.gold_ids = {g["id"] for g in self.gold}
        self.baseline = None
        if baseline and pathlib.Path(baseline).exists():
            self.baseline = summarise(scorer.score(self.gold, scorer.load(baseline)))     # computed from the files, not typed in
        with self._db() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS submissions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, team TEXT NOT NULL, ts TEXT NOT NULL, exact REAL NOT NULL,
                category REAL, urgency REAL, needs_human REAL, recall REAL, json_only REAL, hard_exact REAL,
                missing INTEGER, file TEXT)""")

    # ------------------------------------------------------------ storage
    def _db(self):
        db = sqlite3.connect(self.folder / "leaderboard.db", timeout=30, isolation_level=None)   # we begin/commit ourselves
        db.row_factory = sqlite3.Row
        return _Closing(db)

    def teams(self):
        path = self.folder / "teams.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def add_team(self, name):
        name = " ".join(name.split())
        if not name:
            raise ValueError("A team needs a name.")
        teams = self.teams()
        if name.lower() in {t.lower() for t in teams}:
            raise ValueError(f"The team {name!r} already exists.")
        teams[name] = "".join(secrets.choice(CODE_ALPHABET) for _ in range(8))
        tmp = self.folder / "teams.json.tmp"
        tmp.write_text(json.dumps(teams, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.folder / "teams.json")
        return teams[name]

    def reset(self):
        with self._db() as db:
            db.execute("DELETE FROM submissions")
        for f in (self.folder / "submissions").glob("*.jsonl"):
            f.unlink()

    # ------------------------------------------------------------ submitting
    def submit(self, team, code, text):
        """Score a predictions file for a team. Returns a dict; raises SubmitError with a message the team can act on."""
        teams = self.teams()
        name = next((t for t in teams if t.lower() == " ".join((team or "").split()).lower()), None)
        if name is None:
            raise SubmitError("Pick your team from the list.")
        if not hmac.compare_digest(teams[name].encode(), (code or "").strip().lower().encode()):
            raise SubmitError("That team code is not right.")
        rows = parse_predictions(text)
        known = [r for r in rows if r["id"] in self.gold_ids]
        if not known:
            raise SubmitError("None of the ids match the test messages. Is this the predictions file for the test set?")
        scored = scorer.score(self.gold, rows)
        m = summarise(scored)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")                                  # two submissions at once cannot both pass the cap
            try:
                used = db.execute("SELECT COUNT(*) FROM submissions WHERE team = ?", (name,)).fetchone()[0]
                if used >= self.max_submissions:
                    raise SubmitError(f"{name} has used all {self.max_submissions} submissions.")
                before = db.execute("SELECT MAX(exact) FROM submissions WHERE team = ?", (name,)).fetchone()[0]
                fname = f"{_safe(name)}_{used + 1}_{int(time.time())}.jsonl"
                with open(self.folder / "submissions" / fname, "w", encoding="utf-8", newline="\n") as f:
                    for r in rows:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                db.execute("INSERT INTO submissions (team, ts, exact, category, urgency, needs_human, recall, json_only, hard_exact, missing, file)"
                           " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                           (name, dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), m["exact"], m["category"], m["urgency"],
                            m["needs_human"], m["recall"], m["json_only"], m["hard_exact"], len(scored["missing"]), fname))
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK") if db.in_transaction else None
                raise
        best = max(m["exact"], before or 0.0)
        return {"team": name, "score": m["exact"], "metrics": m, "missing": len(scored["missing"]),
                "extra": len(rows) - len(known), "submissions_used": used + 1, "submissions_left": self.max_submissions - used - 1,
                "best": best, "new_best": before is None or m["exact"] > before,
                "change_points": self.change(m["exact"]), "best_change_points": self.change(best)}

    def change(self, exact):
        return None if self.baseline is None else round(100 * (exact - self.baseline["exact"]), 1)

    # ------------------------------------------------------------ reading
    def standings(self):
        """One row per team: its best submission, how far above the baseline, and its rank (1 = best; equal scores share a rank)."""
        with self._db() as db:
            subs = [dict(r) for r in db.execute("SELECT * FROM submissions ORDER BY id")]
        per = collections.defaultdict(list)
        for s in subs:
            per[s["team"]].append(s)
        rows = []
        for team in sorted(set(self.teams()) | set(per), key=str.lower):
            mine = per.get(team, [])
            if mine:
                best = max(mine, key=lambda s: (s["exact"], -s["id"]))     # highest score; on a tie the earlier submission
                rows.append({"team": team, "best": best["exact"], "change_points": self.change(best["exact"]),
                             "category": best["category"], "urgency": best["urgency"], "recall": best["recall"],
                             "json_only": best["json_only"], "hard_exact": best["hard_exact"], "submissions": len(mine),
                             "last_ts": mine[-1]["ts"], "best_id": best["id"]})
            else:
                rows.append({"team": team, "best": None, "change_points": None, "category": None, "urgency": None, "recall": None,
                             "json_only": None, "hard_exact": None, "submissions": 0, "last_ts": None, "best_id": None})
        done = sorted((r for r in rows if r["best"] is not None), key=lambda r: (-r["best"], r["best_id"]))
        for r in done:
            r["rank"] = 1 + sum(o["best"] > r["best"] for o in done)
        waiting = [dict(r, rank=None) for r in rows if r["best"] is None]
        return done + waiting

    def export_questions(self, out):
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            for g in self.gold:
                f.write(json.dumps({"id": g["id"], "message": g["message"]}, ensure_ascii=False) + "\n")
        return len(self.gold)


class _Closing:
    """sqlite3's own `with` commits but does not close the connection, which keeps the file locked on Windows."""
    def __init__(self, db):
        self.db = db

    def __enter__(self):
        return self.db

    def __exit__(self, *exc):
        self.db.close()
        return False


def ago(ts):
    """'3 min ago' for an ISO time, so the page shows no clock times."""
    if not ts:
        return "-"
    secs = max(0, (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(ts)).total_seconds())
    if secs < 60:
        return "just now"
    if secs < 3600:
        return f"{int(secs // 60)} min ago"
    if secs < 86400:
        return f"{int(secs // 3600)} h ago"
    return f"{int(secs // 86400)} d ago"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("add-team").add_argument("name")
    sub.add_parser("list-teams")
    sub.add_parser("standings")
    sub.add_parser("export-questions").add_argument("out")
    sub.add_parser("reset").add_argument("--yes", action="store_true", help="really delete every submission")
    a = ap.parse_args()
    board = Board()
    if a.cmd == "add-team":
        try:
            print(f"{a.name}: code {board.add_team(a.name)}   (give this code to the team; it is also in {board.folder / 'teams.json'})")
        except ValueError as e:
            print(e, file=sys.stderr)
            return 2
    elif a.cmd == "list-teams":
        for name, code in board.teams().items():
            print(f"{name}: {code}")
        if not board.teams():
            print("No teams yet. Add one with:  python tools\\leaderboard.py add-team \"Team Tiger\"")
    elif a.cmd == "standings":
        base = board.baseline
        print(f"Baseline: {'n/a' if base is None else scorer.pct(base['exact'])}   ({len(board.gold)} test cases, one case = {100 / len(board.gold):.0f} points)")
        for r in board.standings():
            if r["best"] is None:
                print(f"  -  {r['team']}: no submission yet")
            else:
                ch = "n/a" if r["change_points"] is None else f"{r['change_points']:+.0f} points"
                print(f"  {r['rank']}  {r['team']}: {scorer.pct(r['best'])}  ({ch})  {r['submissions']} submission(s), last {ago(r['last_ts'])}")
    elif a.cmd == "export-questions":
        print(f"wrote {board.export_questions(a.out)} messages (no answers) to {a.out}")
    elif a.cmd == "reset":
        if not a.yes:
            print("This deletes every submission. Run again with --yes to do it.", file=sys.stderr)
            return 2
        board.reset()
        print("all submissions deleted; the teams are kept")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Platform-question text classifier.

Maps the platform's free-text question (plus the home/away teams of the
match it belongs to) into our internal taxonomy:

    family    — one of the strings checked by the questions.question_family
                CHECK constraint (PRD §5)
    side      — payload sub-key our models use to look up the right prob
    payload   — JSON-serialisable kwargs we hand to the model/scorer
    handler   — what the trader should do:
                  - "model" : compute raw_p via probcup.models.* and submit
                  - "manual" : log as a player_prop, skip auto-submit
                  - "skip" : we recognize the question but won't auto-handle
                  - "abstain" : couldn't classify → don't submit

We choose to ABSTAIN rather than guess. A wrong family produces a wrong
probability — and at 1000+ submissions, even small misclassification rates
compound expensively. Better to leave score on the table than to submit
nonsense.

The classifier is rule-based (regex + keyword + team alias matching). It is
the single most test-covered module in the project.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Team name normalisation
# ---------------------------------------------------------------------------
# Platform uses both canonical names and short aliases ("Czechia"). We map
# anything we see → the canonical name we use everywhere else in the code.
_TEAM_ALIASES: dict[str, str] = {
    "czechia": "Czech Republic",
    "south korea": "South Korea",
    "republic of korea": "South Korea",
    "korea republic": "South Korea",
    "ivory coast": "Ivory Coast",
    "cote d'ivoire": "Ivory Coast",
    "united states": "United States",
    "usa": "United States",
    "bosnia and herzegovina": "Bosnia and Herzegovina",
    "bosnia": "Bosnia and Herzegovina",
    "curacao": "Curaçao",
    "cape verde": "Cape Verde",
    "saudi arabia": "Saudi Arabia",
    "new zealand": "New Zealand",
    "dr congo": "DR Congo",
    "congo dr": "DR Congo",
    "türkiye": "Turkey",
    "turkiye": "Turkey",
}


def normalize_team(name: str) -> str:
    return _TEAM_ALIASES.get(name.strip().lower(), name.strip())


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ClassifiedQuestion:
    family: str
    side: str | None
    payload: dict = field(default_factory=dict)
    handler: str = "model"     # model | manual | skip | abstain
    confidence: str = "high"   # high | medium | low
    note: str = ""             # human-readable detail about the match


def _both_teams_in(text: str, home: str, away: str) -> bool:
    return home.lower() in text.lower() and away.lower() in text.lower()


def _team_mentioned(text: str, team: str) -> bool:
    aliases = [team.lower()]
    # add any reverse aliases that map to this team
    for k, v in _TEAM_ALIASES.items():
        if v.lower() == team.lower():
            aliases.append(k)
    return any(a in text.lower() for a in aliases)


def _extract_threshold(text: str) -> int | None:
    """'2 or more', '5 or more total' → returns the int."""
    m = re.search(r"\b(\d+)\s+or\s+more\b", text, re.I)
    if m:
        return int(m.group(1))
    m = re.search(r"\bat\s+least\s+(\d+)\b", text, re.I)
    if m:
        return int(m.group(1))
    m = re.search(r"\b(\d+)\s+or\s+fewer\b", text, re.I)
    if m:
        # caller decides direction
        return int(m.group(1))
    return None


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------
def classify(
    question: str,
    *,
    home_team: str,
    away_team: str,
) -> ClassifiedQuestion:
    """Return a ClassifiedQuestion for `question`. Handler 'abstain' if we
    couldn't confidently map."""
    q = question.strip()
    qlower = q.lower()
    h = normalize_team(home_team)
    a = normalize_team(away_team)

    # ----- 1) Win-the-match (1X2 home/away) ---------------------------
    m = re.match(r"will\s+(.+?)\s+win the match\??$", qlower)
    if m:
        winner_name = m.group(1)
        if _team_mentioned(winner_name, h):
            return ClassifiedQuestion("1x2", "home", {"side": "home"})
        if _team_mentioned(winner_name, a):
            return ClassifiedQuestion("1x2", "away", {"side": "away"})
        return ClassifiedQuestion(
            "1x2", None, {}, handler="abstain", confidence="low",
            note=f"couldn't match winner '{winner_name}' to home/away",
        )

    # ----- 2) Draw at full time -------------------------------------------
    if re.search(r"\bdraw\b|will the match be a draw", qlower) and "halftime" not in qlower:
        return ClassifiedQuestion("1x2", "draw", {"side": "draw"})

    # ----- 3) HT tied -----------------------------------------------------
    if re.search(r"\bat halftime,?\s+will the match be tied\??$", qlower) \
       or re.search(r"\bwill the match be tied at halftime\b", qlower):
        return ClassifiedQuestion("ht_state", "tied", {"side": "tied"})

    # ----- 4) Both teams to score AND O2.5 (compound) ---------------------
    if "both teams score" in qlower and "3 or more total goals" in qlower:
        return ClassifiedQuestion(
            "compound", "btts_and_over_2_5", {"side": "btts_and_over_2_5"}
        )
    if "both teams to score" in qlower and not _is_2h_or_ht(qlower):
        return ClassifiedQuestion("btts", "yes", {"side": "yes"})

    # ----- 4b) Dual compound: "X scores first goal of game AND Y scores in 2H"
    # Checked BEFORE single-team rules so it doesn't get eaten by the greedy
    # "Will <X> score in the second half?" pattern.
    if "first goal of the game" in qlower and "second half" in qlower:
        return ClassifiedQuestion(
            "compound", "first_and_2h", {},
            handler="skip", confidence="medium",
            note="dual-team first+2H compound not modeled",
        )

    # ----- 5) Total goals (over / under) ---------------------------------
    m = re.search(r"will the match have (\d+)\s+or more total goals", qlower)
    if m:
        n = int(m.group(1))
        if n == 3:
            return ClassifiedQuestion("totals", "over_2_5", {"side": "over_2_5"})
        return ClassifiedQuestion(
            "totals", f"over_{n - 1}_5", {"side": f"over_{n - 1}_5", "threshold": n},
            handler="skip", confidence="medium",
            note=f"recognised totals ≥{n} but only over_2_5 model wired",
        )
    m = re.search(r"will the match have (\d+)\s+or fewer total goals", qlower)
    if m:
        n = int(m.group(1))
        # "2 or fewer" = under 2.5 = complement of over_2_5
        return ClassifiedQuestion(
            "totals", "under_2_5", {"side": "under_2_5", "threshold": n},
        )

    # ----- 6) Second-half total goals ------------------------------------
    if "second half have" in qlower and "total goals" in qlower:
        n = _extract_threshold(qlower)
        return ClassifiedQuestion(
            "half_team", f"2h_total_{n or '?'}plus", {"threshold": n},
            handler="skip", confidence="medium",
            note="2H totals not modeled yet",
        )

    # ----- 7) Offsides 2+ for a team -------------------------------------
    m = re.match(r"will\s+(.+?)\s+be caught offside\s+(\d+)\s+or more times\??$", qlower)
    if m:
        team_name, n = m.group(1), int(m.group(2))
        side = "home" if _team_mentioned(team_name, h) else "away"
        return ClassifiedQuestion(
            "offsides_2plus", side, {"side": side, "threshold": n},
        )

    # ----- 8) Team scores in 2H ------------------------------------------
    m = re.match(r"will\s+(.+?)\s+score in the second half\??$", qlower)
    if m:
        team_name = m.group(1)
        side = "home_2h" if _team_mentioned(team_name, h) else "away_2h"
        return ClassifiedQuestion("half_team", side, {"side": side})

    # ----- 9) Team scores at least N goals (full match) ------------------
    m = re.match(r"will\s+(.+?)\s+score at least\s+(\d+)\s+goal", qlower)
    if m:
        team_name, n = m.group(1), int(m.group(2))
        side = "home" if _team_mentioned(team_name, h) else "away"
        # P(team_goals >= n). We wire this in price() using the Dixon-Coles λ.
        return ClassifiedQuestion(
            "half_team", f"{side}_full_{n}plus",
            {"side": f"{side}_full_{n}plus", "team": side,
             "threshold": n, "window": "full"},
        )

    # ----- 10) Penalty awarded -------------------------------------------
    if "penalty kick" in qlower and "red card" not in qlower:
        if "or a red card" in qlower:
            pass  # falls through below
        else:
            return ClassifiedQuestion("penalty", "yes", {"side": "yes"})

    # ----- 11) Penalty OR red card (compound) ----------------------------
    if "penalty kick" in qlower and "red card" in qlower:
        return ClassifiedQuestion(
            "compound", "penalty_or_red", {"side": "penalty_or_red"},
            handler="skip", confidence="medium",
            note="penalty-OR-red compound not modeled yet",
        )

    # ----- 12) Cards in 2H (total) — checked BEFORE full-match cards so
    # "Will there be N or more total cards shown in the second half?" doesn't
    # get eaten by the full-match rule below.
    m = re.search(
        r"will there be\s+(\d+)\s+or more (?:total\s+)?cards shown in the second half",
        qlower,
    )
    if m:
        n = int(m.group(1))
        return ClassifiedQuestion(
            "cards_half", f"2h_{n}plus",
            {"threshold": n, "side": f"2h_{n}plus"},
        )

    # ----- 13) Cards (total full match) ---------------------------------
    m = re.search(r"will there be\s+(\d+)\s+or more total cards shown\b", qlower)
    if m:
        n = int(m.group(1))
        return ClassifiedQuestion(
            "cards_match", f"{n}plus", {"side": f"{n}plus", "threshold": n},
        )

    # ----- 14) Cards per team per half ----------------------------------
    m = re.match(
        r"will\s+(.+?)\s+receive at least\s+(\d+)\s+card(?:s)?\s+in the second half\??$",
        qlower,
    )
    if m:
        team_name, n = m.group(1), int(m.group(2))
        side = "home" if _team_mentioned(team_name, h) else "away"
        return ClassifiedQuestion(
            "cards_half", f"{side}_2h_{n}plus",
            {"side": f"{side}_2h_{n}plus", "team": side, "threshold": n},
            handler="skip", confidence="medium",
            note="per-team per-half cards not differentiated yet",
        )

    # ----- 15) Cards: team comparative ----------------------------------
    m = re.match(
        r"will\s+(.+?)\s+receive more cards than\s+(.+?)\??$",
        qlower,
    )
    if m:
        a_name, b_name = m.group(1), m.group(2)
        side = "home_more" if _team_mentioned(a_name, h) else "away_more"
        return ClassifiedQuestion(
            "cards_match", side,
            {"side": side, "comparator": True},
            handler="skip", confidence="medium",
            note="cards-comparative model not wired",
        )

    # ----- 16) Fouls comparative ----------------------------------------
    m = re.match(
        r"will\s+(.+?)\s+commit more fouls than\s+(.+?)\??$",
        qlower,
    )
    if m:
        a_name = m.group(1)
        side = "home_more" if _team_mentioned(a_name, h) else "away_more"
        return ClassifiedQuestion(
            "other", f"fouls_{side}", {"side": side, "stat": "fouls"},
            handler="skip", confidence="medium",
            note="fouls family not modeled",
        )

    # ----- 17) HT comparative corners -----------------------------------
    m = re.match(
        r"at halftime,?\s+will\s+(.+?)\s+have more corner kicks than\s+(.+?)\??$",
        qlower,
    )
    if m:
        a_name = m.group(1)
        side = "home_more" if _team_mentioned(a_name, h) else "away_more"
        return ClassifiedQuestion(
            "corners_ht_comparative", side, {"side": side, "half": "ht"},
        )

    # ----- 18) Second-half comparative corners --------------------------
    m = re.match(
        r"in the second half,?\s+will\s+(.+?)\s+have more corner kicks than\s+(.+?)\??$",
        qlower,
    )
    if m:
        a_name = m.group(1)
        side = "home_more" if _team_mentioned(a_name, h) else "away_more"
        return ClassifiedQuestion(
            "corners_ht_comparative", f"2h_{side}",
            {"side": f"2h_{side}", "half": "2h"},
        )

    # ----- 19) Full-match comparative corners (no 'in second half') -----
    m = re.match(
        r"will\s+(.+?)\s+(?:finish with|have)\s+more corner kicks than\s+(.+?)\??$",
        qlower,
    )
    if m and "halftime" not in qlower and "second half" not in qlower:
        a_name = m.group(1)
        side = "home_more" if _team_mentioned(a_name, h) else "away_more"
        return ClassifiedQuestion(
            "corners_ht_comparative", f"full_{side}",
            {"side": f"full_{side}", "half": "full"},
        )

    # ----- 20) Team has N+ corners (per team count) ---------------------
    m = re.match(
        r"will\s+(.+?)\s+have\s+(\d+)\s+or more corner kicks\??$",
        qlower,
    )
    if m:
        team_name, n = m.group(1), int(m.group(2))
        side = "home" if _team_mentioned(team_name, h) else "away"
        return ClassifiedQuestion(
            "corners_ht", f"{side}_{n}plus",
            {"side": f"{side}_{n}plus", "team": side, "threshold": n, "half": "full"},
            handler="skip", confidence="medium",
            note="per-team corner threshold not directly wired",
        )

    # ----- 21) SoT comparative (2H) -------------------------------------
    m = re.match(
        r"will\s+(.+?)\s+have more shots on target than\s+(.+?)\s+in the second half\??$",
        qlower,
    )
    if m:
        a_name = m.group(1)
        side = "home_more_2h" if _team_mentioned(a_name, h) else "away_more_2h"
        return ClassifiedQuestion("sot_comparative", side, {"side": side})

    # ----- 22) Team has N+ SoT (full / 2H) -------------------------------
    m = re.match(
        r"will\s+(.+?)\s+have\s+(\d+)\s+or more shots on target(?:\s+in the second half)?\??$",
        qlower,
    )
    if m:
        team_name, n = m.group(1), int(m.group(2))
        side_team = "home" if _team_mentioned(team_name, h) else "away"
        window = "2h" if "second half" in qlower else "full"
        return ClassifiedQuestion(
            "sot_comparative", f"{side_team}_{n}plus_{window}",
            {"side": f"{side_team}_{n}plus_{window}", "team": side_team,
             "threshold": n, "window": window},
        )

    # ----- 23) Total SoT 2H ---------------------------------------------
    m = re.search(
        r"will there be\s+(\d+)\s+or more total shots on target in the second half",
        qlower,
    )
    if m:
        return ClassifiedQuestion(
            "sot_comparative", f"total_2h_{m.group(1)}plus",
            {"threshold": int(m.group(1)), "window": "2h"},
            handler="skip", confidence="medium",
            note="total SoT model not wired",
        )

    # ----- 24) Both teams ≥ 1 SoT at HT ---------------------------------
    if "both teams have at least 1 shot on target" in qlower and "halftime" in qlower:
        return ClassifiedQuestion(
            "other", "both_teams_sot_ht", {},
            handler="skip", confidence="medium",
            note="both-teams-SoT-HT family not modeled",
        )

    # ----- 25) First goal of the second half ----------------------------
    m = re.match(
        r"will\s+(.+?)\s+score the first goal of the second half\??$",
        qlower,
    )
    if m:
        return ClassifiedQuestion(
            "first_event", "team_2h_first", {"team_text": m.group(1)},
            handler="skip", confidence="medium",
            note="first goal of 2H not modeled",
        )

    # ----- 26) Goals scored comparative in 2H ---------------------------
    m = re.match(
        r"will\s+(.+?)\s+score more goals than\s+(.+?)\s+in the second half\??$",
        qlower,
    )
    if m:
        return ClassifiedQuestion(
            "other", "goals_2h_comparative", {},
            handler="skip", confidence="medium",
            note="goals 2H comparative not modeled",
        )

    # ----- 27) Player props ---------------------------------------------
    # Free-form "Will <Player Name> have/score/take/assist ..." that isn't a
    # known team. Use case-insensitive "Will " prefix; then extract a
    # capitalised multi-word name from the original-case string and confirm
    # it isn't a team alias.
    m = re.match(
        r"will\s+(\S+(?:\s+\S+)+?)\s+(have|score|take|assist|win|hit|net)\b",
        q, re.IGNORECASE,
    )
    if m:
        candidate = m.group(1)
        # Player names are multi-word and start with a capital letter.
        is_multi_word = " " in candidate
        starts_capital = candidate[:1].isupper()
        is_team = (
            _team_mentioned(candidate, h)
            or _team_mentioned(candidate, a)
            or candidate.lower() in {h.lower(), a.lower()}
        )
        if is_multi_word and starts_capital and not is_team:
            stat = "unknown"
            if "shot on target" in qlower:
                stat = "shots_on_target"
            elif "score a goal" in qlower or "score a header" in qlower:
                stat = "goals"
            elif "assist" in qlower:
                stat = "assists"
            return ClassifiedQuestion(
                "player_prop", "yes",
                {"player": candidate, "stat": stat},
                handler="manual", confidence="high",
                note="player prop — use props_calculator.py",
            )

    # ----- 29) Final fallback — abstain ---------------------------------
    return ClassifiedQuestion(
        "unclassified", None, {"raw": q},
        handler="abstain", confidence="low",
        note="no rule matched",
    )


def _is_2h_or_ht(qlower: str) -> bool:
    return "second half" in qlower or "halftime" in qlower or "first half" in qlower

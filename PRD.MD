# Jump Probability Cup — Quant Forecasting System PRD

**Owner:** [you]
**Competition window:** June 11 – July 19, 2026
**Document version:** v0.1 (Draft, June 10, 2026)
**Goal:** Win the fellowship.

---

## 1. Executive Summary

Build a probabilistic forecasting system for the Jump Trading Probability Cup, hosted on SportsPredict. The platform asks users to submit a probability (0–100%) for ~10 binary questions per match across all 104 FIFA World Cup 2026 matches. Scoring is **relative Brier with stage multipliers** (confirmed from the official scoring page):

```
points_per_question = (Field_Average_Brier − Your_Brier) × 100 × stage_multiplier
```

Stage multipliers: **Group = 1×, Elimination = 2×, Final = 3×**. Predictions can be updated until kickoff; only the final submission counts. Total score = sum of points across all your settled predictions.

Brier is a proper scoring rule, so honest calibrated probabilities maximize your expected per-question contribution. The relative structure means **you only score positive points by being better than the crowd average on a given question** — and you go negative when you're worse. The system's job is therefore to produce the most accurate per-question probability estimates a single operator can produce in 5.5 weeks — and submit on every question where we can beat the crowd.

**Working hypothesis for edge:** the median competitor is a sports fan with intuition but no model. Many will leave sliders at or near 50% on unfamiliar questions (corners, offsides, card counts, player props) or make systematically biased calls on compound questions (e.g., naively multiplying marginals). A modest quantitative model that systematically deviates from the crowd average in the correct direction on these questions will dominate over a 1,000+ prediction sample — and the late-stage 2×/3× multipliers reward modeling depth on knockouts and the final.

---

## 2. Goals, Non-Goals, and Success Metrics

### 2.1 Goals (in priority order)

1. Maximize total Probability Cup points by tournament end.
2. Hit a high prediction volume (target: **≥ 800 settled predictions**, see §4.2) — every skipped question is 0 points; every submitted question is a +/− points opportunity vs. crowd.
3. Maintain calibration: predicted probability ≈ empirical frequency, bucketed at 10% intervals. Calibration is the prerequisite for consistently beating crowd Brier.
4. Build artifacts (notebooks, write-up, code) that demonstrate process to Jump if interviewed.

### 2.2 Non-Goals

- Profit. There is no money mechanic; chasing "EV" outside the scoring rule is a distraction.
- General-purpose product. This is a single-tournament tool.
- Beating the best soccer modelers in the world. Beating the *median Probability Cup entrant* is the bar.
- Automation/scraping that violates the Official Rules — disqualification is the worst possible outcome.

### 2.3 Success Metrics

| Metric                    | Target                            | Stretch                  |
|---------------------------|-----------------------------------|--------------------------|
| Final leaderboard rank    | Top 20 globally                   | #1 eligible              |
| Volume (settled questions)| 800                               | 1,200+                   |
| Brier score (overall)     | ≤ 0.20                            | ≤ 0.17                   |
| Calibration error (ECE)   | ≤ 5%                              | ≤ 3%                     |
| Mean points per question  | ≥ +1.5 (i.e. avg 1.5 Brier-pts above field) | ≥ +3.0           |
| Edge vs. 50% baseline     | ≥ +0.05 Brier improvement         | ≥ +0.08                  |

*Brier baseline of "always 50%" = 0.25. A model averaging 0.20 absolute = ~+5 points per question if the field averages 0.25 — but the field will be sharper than 50% on match-outcome questions, so realized per-question points will vary by family.*

---

## 3. Scoring Mechanics & Theory of Edge

### 3.1 What the screenshots tell us

Each question is binary (yes/no), with a slider from 0–100% defaulting to 50%. Examples observed:
- *At halftime, will Czechia have more corner kicks than South Korea?*
- *Will South Korea be caught offside 2 or more times?*
- *Will there be 2 or more total cards shown in the second half?*

There is no quoted market price; the slider IS your submitted probability.

### 3.2 The Cup's actual scoring formula

Verbatim from https://sportspredict.com/probabilitycup/scoring:

> "Your Brier Score is the squared distance between your prediction and the outcome."
> "Relative scoring means you only earn points by being better than the crowd on that specific question."

Per-question points:
```
your_brier   = (your_probability − outcome)²        # outcome ∈ {0, 1}
field_brier  = mean over all participants' briers on this question
points       = (field_brier − your_brier) × 100 × stage_multiplier
```

Stage multipliers: **Group = 1×, Elimination = 2×, Final = 3×**.

Total Cup score = sum of `points` over all your settled questions.

**Implications:**

- **Skipping = 0 points.** Submitting = ± points. Every reasonable submission has positive expected value if you're calibrated.
- **The benchmark is the crowd, not the truth.** You can be "miscalibrated" in absolute terms and still score positively if the crowd is more miscalibrated.
- **Late-stage matters disproportionately.** A correctly-priced knockout question is worth 2× a group-stage question; the Final is 3×. Allocate modeling depth accordingly.
- **Updates are allowed until kickoff** — only the final submission counts. Plan a refresh cadence (T-24h → T-3h → T-30min) per §8.2.
- **No t-statistic / no √N reward.** Earlier drafts assumed a SMART rating; the Cup doesn't use it. Volume helps only via the simple sum — a bad submission and a good submission don't cancel each other any worse than via direct point addition.

### 3.3 The proper-scoring-rule consequence

Brier is a proper scoring rule. Subtracting a constant (`field_brier`) and applying a positive multiplier preserves properness — the EV-maximizing submission is still your *true* believed probability. There is no "be aggressive" or "be conservative" lever — only "be accurate."

But "accurate" is now framed against the crowd: an honest 50% earns +0 points if the field is also at 50% and +/− points to the extent the field is sharper or more biased than you. Therefore:

1. **Match-outcome questions** — the field will likely be near a devigged market. Tiny edges. Submit a well-blended (market-heavy) probability; expect small per-question points.
2. **Boring count questions (corners/cards/offsides)** — the field will likely be near 50%. Your model deviates meaningfully and consistently. Big per-question points if calibrated.
3. **Compound questions (BTTS ∩ O2.5, win-to-nil)** — the field will likely multiply marginals (independence trap). Your joint-Poisson model collects the full gap. Highest per-question expected points.

The project is therefore a **two-part probability estimation** problem: model the *outcome* AND model what the *crowd* will submit. The second is implicit (we don't see live submission distributions), but informs which questions are worth leaning into.

### 3.4 Sources of edge

| Source                                       | Why it works                                                                                       | Difficulty |
|----------------------------------------------|----------------------------------------------------------------------------------------------------|------------|
| Statistical models on boring questions       | Casual fans leave corners/offsides/cards at 50%; Poisson models give meaningful deviations         | Low        |
| Devigged sharp-bookmaker prices              | Pinnacle/Betfair on match-result questions are near-fair; pull, devig, submit                      | Low        |
| Lineup & news ingestion (1h pre-match)       | Late team news (injuries, rotation) often missed by casuals                                        | Medium     |
| 48-team format adjustments                   | Historical base rates assume 32-team format; new format = bigger group stage variance              | Medium     |
| Live re-prediction (if allowed)              | Update probabilities mid-match as state changes                                                    | Confirm rules first |
| Referee modeling                             | Card counts depend heavily on referee; referee data is public and underused                        | Medium     |

---

## 4. Strategy

### 4.1 Operating philosophy

> "Submit a calibrated probability on every question we're offered. Lean meaningfully where our model has a real edge over the crowd. Where we have no edge, submit our best honest estimate — including 50% if that's genuinely what we believe — and accept the small per-question variance."

Two failure modes under relative scoring:

1. **Overconfidence** — a 95% prediction that resolves wrong is a Brier of 0.9025. If the field averaged 0.25 on that question, you lose `(0.25 − 0.9025) × 100 = −65 points` on a single question. Group-stage = −65; final = −195. It takes many wins to undo one disaster.
2. **Crowd-blindness** — sitting at 50% when the crowd is sharp on a 1X2 question bleeds small but persistent negative points. Default to 50% only when you have *no* signal, not as a "safe" hedge against a market-aware crowd.

Practical rule: aim for *small, frequent, well-grounded* deviations from the crowd. On high-information questions (1X2, totals) blend toward the devigged market. On low-information / casual-bias questions (boring counts, compounds), lean into the model.

### 4.2 Volume target

- 104 matches × ~10 pre-match questions = ~1,040 pre-match opportunities.
- Realistic submission target:
  - **80–95% participation on pre-match** = ~830–990 predictions.
  - **Stretch:** participate on every offered question = ~1,040+.
- This requires answering pre-match questions for *every* match, including ones with teams we know nothing about. Use the model + market devig pipeline; do not skip.
- **In-game scope: unverified** — see §5.9 banner. If live questions are part of the Cup, add ~200–300 watched-match live submissions to the target.

### 4.3 Group stage front-loading

- Group stage: 72 matches in 16 days (June 11 – June 27).
- Knockouts: 32 matches in ~3 weeks.
- **~70% of total prediction opportunities are in the first 40% of the tournament.** Front-load engineering effort to be operational on Day 1.

---

## 5. Question Taxonomy & Models

Predictions cluster into ~7 question families. Each gets its own model.

### 5.1 Match outcome (1X2, totals)

- **Family:** Will Team X win? Will the match go over 2.5 goals?
- **Model:** Bivariate Poisson with team-strength parameters (Dixon-Coles correction for low-score correlation).
  - λ_home = attack_home × defense_away × home_advantage × competition_factor
  - λ_away = attack_away × defense_home × competition_factor
- **Data:** Last 24 months of international + top-5 league club data per player, ClubElo for team strength, FIFA rankings as priors.
- **Sanity check:** Devigged Pinnacle 1X2 odds. If model disagrees by > 8 percentage points, distrust the model.

### 5.2 Halftime corners (per-team and comparative)

- **Family:** Will Team A have more corners than Team B at HT?
- **Model:** Each team's HT corners ~ Poisson(λ).
  - λ_team_HT = (team_corners_per90 × opp_corners_conceded_per90 × pace_factor) × 0.45
  - 0.45 reflects that ~45% of match corners occur in 1st half.
- **Comparative question:** P(A > B at HT) computed from Skellam distribution (difference of independent Poissons), with a small adjustment for positive correlation (game state effects).
- **Data:** FBref team match logs (corners), Understat.

### 5.3 Offsides counts (2+)

- **Family:** Will Team X be caught offside ≥ 2 times?
- **Model:** Offsides ~ Poisson(λ_match). λ depends on:
  - Team tactical style (high line vs. deep block opposition → more offsides against)
  - Striker profile (some forwards habitually offside)
  - Referee strictness on offside calls
- **Quick win:** P(X ≥ 2) = 1 − e^(−λ)(1 + λ). With league-average λ ≈ 1.8 per team, P(≥2) ≈ 0.54 — so "yes" is the default lean, not 50%.
- **Data:** FBref miscellaneous stats, league averages by team.

### 5.4 Card counts (per half, per match)

- **Family:** Will there be ≥ 2 cards in the 2nd half?
- **Model:** Cards ~ Poisson(λ). λ influenced by:
  - Referee average cards/match (heavy heterogeneity — Italian and South American refs much higher than English)
  - Rivalry/competition intensity
  - 2nd half ≈ 60% of total match cards (fatigue, frustration, late tackles)
- **Data:** Transfermarkt referee profiles, FBref match miscellaneous.

### 5.5 Player props (shots, passes, goals)

- **Family:** Will Player Y record ≥ Z shots?
- **Model:** Per-90 stat from last 18 months × expected minutes × matchup adjustment.
- **Caveats:**
  - International form ≠ club form for many players
  - Minutes are highly uncertain — rotation in group stage knockout games is common
  - Skip the question if expected minutes < 45.
- **Data:** FBref player season stats, FotMob lineup probabilities.

### 5.6 First-event questions

- **Family:** Will Team X score first? Will there be a goal in the first 15 minutes?
- **Model:** First-goal time follows roughly Exponential(λ_goals_per_min). For 2.7-goal matches, λ ≈ 0.03/min, P(goal by 15') ≈ 36%.
- **Conditional team:** Split λ between teams by attack-strength ratio.

### 5.7 Knockout-specific (extra time, penalties)

- **Family:** Will the match go to extra time? Penalties?
- **Model:** Historical World Cup base rates conditional on team-strength gap.
  - ~25% of World Cup knockout matches go to ET historically.
  - Probability rises sharply when team-strength gap < 0.3 Elo standard deviations.
- **Data:** Historical World Cup match logs (1990-onwards, 168 knockout matches).

### 5.8 Compound, penalty, and half-specific questions

This family emerged from inspecting actual platform questions. They sit between the "atomic" Poisson questions (corners, cards) and the structured outcome questions (1X2). Most are compositions of existing models — handle with care to avoid the **independence trap** (treating correlated events as independent).

#### 5.8.1 Compound questions (e.g., BTTS AND Over 2.5)

**Example:** *"Will both teams score AND the match have 3 or more total goals?"*

**Common trap:** treating the two conditions as independent and multiplying. BTTS and O2.5 are **strongly positively correlated** — if both teams score, the total is already ≥ 2, so P(O2.5 | BTTS) is much higher than P(O2.5) alone. Casual players who naively multiply will systematically underestimate this question.

**Correct joint probability:**
```
P(BTTS ∩ O2.5)
  = P(home ≥ 1) × P(away ≥ 1) − P(home = 1) × P(away = 1)
  = (1 − e^(−λ_h))(1 − e^(−λ_a)) − λ_h × λ_a × e^(−(λ_h + λ_a))
```

*Worked example:* World Cup match with λ_h = 1.35, λ_a = 1.15:
- P(BTTS) ≈ 0.51
- P(O2.5) ≈ 0.58
- Independence-assumption (wrong) answer: 0.51 × 0.58 = **0.296**
- Correct joint: **≈ 0.39**

A 9-percentage-point edge against anyone who multiplied. This is exactly the kind of question to lean into.

**Related compound patterns to expect:**
- Team A wins AND O2.5
- BTTS AND a goal in the 1st half
- Team to win to nil (win ∩ opponent doesn't score) = P(win) − P(win ∩ opponent ≥ 1 goal)
- Both teams to score in *each half* (much rarer than BTTS overall)

For each, compute the joint directly from the bivariate Poisson rather than multiplying marginals.

#### 5.8.2 Penalty awarded

**Example:** *"Will a penalty kick be awarded in the match?"*

**Model:** P(≥ 1 penalty) = 1 − e^(−λ_pen).

**Empirical λ_pen by competition (excluding shootouts):**
| Competition              | λ_pen (penalties/match) | P(≥1 pen) |
|--------------------------|------------------------|-----------|
| Premier League           | 0.28                   | 0.24      |
| La Liga                  | 0.30                   | 0.26      |
| World Cup, group stage   | 0.22                   | 0.20      |
| World Cup, knockouts     | 0.26                   | 0.23      |

**Key adjusters (in priority order):**
1. **Referee tendency** — top-quartile officials award ~2× the median rate. This is the dominant signal. Pull referee assignments from FIFA pre-match and look up career penalty rate (Transfermarkt has it).
2. **VAR effect** — modern World Cups with VAR see ~10–15% higher pen rates than pre-VAR baselines.
3. **Team profile** — teams that play high crosses + box presence draw more (e.g., England, Mexico); teams that defend deep concede more.

**Sanity range:** P(penalty) should fall in **[0.15, 0.50]**. Submissions outside that range should require justification.

#### 5.8.3 Half-specific outcomes

**Examples:**
- *"At halftime, will the match be tied?"*
- *"Will South Korea score in the second half?"*

**Halftime score distribution:**
λ_h_HT = λ_h × 0.45, λ_a_HT = λ_a × 0.45 (empirically, ~45% of goals occur in 1st half)

```
P(HT tied) = Σ_{k≥0} P(home_HT = k) × P(away_HT = k)
           = e^(−(λ_h_HT + λ_a_HT)) × Σ_{k≥0} (λ_h_HT × λ_a_HT)^k / (k!)²
```

The sum converges fast — k = 0, 1, 2 covers >99% of the mass. Typical P(HT tied) for a moderate match: **0.35–0.45**, dominated by 0-0 and 1-1.

**Team scores in specific half:**
```
λ_team_2H = λ_team × 0.55     (55% of goals in 2nd half)
P(team scores in 2H) = 1 − e^(−λ_team_2H)
```

*Example:* SK with λ_SK = 1.3 → P(SK scores in 2H) = 1 − e^(−0.715) ≈ **0.51**.

**Trap:** casuals will see "South Korea scoring in the second half" as effectively a coin flip without realizing that *most teams in most matches* are above 50% on this — only weak teams against strong defenses fall below.

#### 5.8.4 Half-specific comparative stats

**Example:** *"Will South Korea have more shots on target than Czechia in the second half?"*

Direct extension of the corners Skellam approach (§5.2), substituting SoT for corners and applying the 2nd-half multiplier:

```
λ_SK_SoT_2H  = SK_SoT_per90 × CZ_SoT_conceded_per90 × pace_factor × 0.55
λ_CZ_SoT_2H  = CZ_SoT_per90 × SK_SoT_conceded_per90 × pace_factor × 0.55

P(SK_SoT > CZ_SoT in 2H) = scipy.stats.skellam.sf(0, λ_SK_SoT_2H, λ_CZ_SoT_2H)
```

**Adjuster:** in the 2nd half, the team that's *trailing* tends to take more shots (and on target) than the rate implied by team-strength alone. If the model is being used live (after seeing HT score), apply a score-state multiplier from §5.9.4.

**Typical magnitudes:** ~2.5 SoT per team in the 2nd half for an even match. With small λs, the Skellam distribution puts substantial mass on draws, so P(A > B) rarely exceeds 0.70 even for a clear favorite. **Beware overconfident comparative-stat predictions.**

#### 5.8.5 Total cards above a threshold

**Example:** *"Will there be 4 or more total cards shown?"*

Already covered by the §5.4 framework, with full-match λ rather than half-match.

**Typical World Cup match:** λ_total_cards ≈ 3.5–4.5. For λ = 4.0, P(≥ 4) = 1 − Σ_{k=0}^{3} P(X = k) ≈ **0.57**.

**Trap:** "4 cards" *feels* like a lot, so casuals default below 50%. The data says most matches clear that bar. Default lean on "≥ 4 cards" should be **slightly above 50%**, not below, with referee strictness as the main shifter.

#### 5.8.6 Question-family decision table (for fast pricing)

When a question opens, classify it within seconds:

| Question pattern                              | Family       | Model                          | Section |
|-----------------------------------------------|--------------|--------------------------------|---------|
| Will Team X win?                              | 1X2          | Dixon-Coles + market blend     | §5.1    |
| At HT, will Team A have more [stat] than B?   | Comparative  | Skellam, HT-scaled             | §5.2 / §5.8.4 |
| Will Team X be caught offside ≥ N times?      | Atomic count | Poisson(λ_offsides)            | §5.3    |
| Will there be ≥ N cards in [half / match]?    | Atomic count | Poisson(λ_cards)               | §5.4 / §5.8.5 |
| Will Player Y record ≥ N [stat]?              | Player prop  | Per-90 × minutes               | §5.5    |
| Will Team X score first?                      | First-event  | Exponential split              | §5.6    |
| Will match go to ET / penalties?              | Knockout     | Historical base rate           | §5.7    |
| Will [event A] AND [event B] both happen?     | Compound     | Joint from bivariate Poisson   | §5.8.1  |
| Will a penalty be awarded?                    | Penalty      | Poisson(λ_pen) + referee adj   | §5.8.2  |
| At HT, will the match be tied?                | HT state     | HT-scaled bivariate Poisson    | §5.8.3  |
| Will Team X score in 2H?                      | Half-team    | 1 − e^(−λ × 0.55)              | §5.8.3  |
| Will [event] happen in the next N minutes?    | In-game      | Live grid lookup               | §5.9    |

This table goes on the dashboard. When in doubt, classify first, then price.

### 5.9 In-Game (live) questions — **VERIFY BEFORE SKIPPING**

> ⚠️ **Status uncertain.** An earlier WebFetch summary claimed the Cup is pre-match only ("markets close before matches start"), but that summary turned out to be unreliable on a related point (see §13.2). **Confirm on the live site / by observing a Day-1 match** before committing to skip this section. If live questions exist, §8.5 (live ops protocol) is back on the roadmap.

This is a distinct problem class from pre-match. Treat it as a separate sub-system with its own data flow, models, and operating procedure.

#### 5.9.1 Expected question types

Based on the platform's stated live mechanics and standard live-prediction-market patterns:

- **Next-event:** "Will the next goal be scored by Team A?" / "Will there be a corner in the next 5 minutes?"
- **Remainder-of-half:** "Will there be another goal before halftime?"
- **Remainder-of-match:** "Will the leading team hold the lead?" / "Will the match end in a draw?"
- **State-conditional totals:** "Will the match finish with 3+ total goals?" (asked at minute 60 with score 1-1)
- **Live player:** "Will Player X be subbed off before the 80th minute?" / "Will Player X score before halftime?"
- **Discipline:** "Will there be another card before full time?"

Open windows are typically short (seconds to one half). Questions resolve within the same match.

#### 5.9.2 Why in-game is a different problem

Pre-match is a clean Bayesian setup: prior + data → probability. In-game adds three complications:

1. **Speed.** A "next 5 minutes" question opening at minute 73 must be answered in seconds. Compute-under-pressure does not work; precomputation does.

2. **State-dependent rates.** Pre-match λ is a full-match expectation. In-game λ must be **time-decayed AND state-adjusted**:
   ```
   λ_remaining = λ_full × (time_remaining / 90) × state_multiplier
   ```
   `state_multiplier` captures:
   - Score effect (trailing team's xG/min rises ~20%, leading team's drops ~15%)
   - Red-card effect (sender's λ × 0.65, opponent's × 1.50)
   - Late-game tempo (minutes 75-90 see ~40% higher per-minute goal rate)
   - Post-goal momentum (~1.2x for ~5 minutes after a goal, then fades)

3. **You're racing the platform AI.** Per the founder, the platform's AI updates prices live based on game events. Your edge is now **relative** — you don't need to be correct in absolute terms, you need to be more correct or faster than the AI. Realistic edge sources:
   - AI may overreact to early goals (early goals predict less than late goals).
   - AI may be slow on red cards if its feed lags.
   - AI may miss subtle signals (key player limping, manager tactical change).

#### 5.9.3 The pre-computed live grid (core architectural choice)

Solve the speed problem by precomputing.

Before each match, build a lookup table:

```
For each (minute ∈ {15, 30, 45, 60, 75, 85},
          home_score ∈ {0..5},
          away_score ∈ {0..5},
          home_reds ∈ {0, 1},
          away_reds ∈ {0, 1}):

    Compute λ_home_remaining, λ_away_remaining (time × state)
    Store:
      P(home scores next)
      P(away scores next)
      P(no more goals)
      P(>=1 corner in next 3/5/10 min)
      P(>=1 card in next 10/15 min)
      P(leader holds lead)
      P(draw at full time)
      ... (per question family)
```

Stored as a nested dict in memory (~10k entries, < 5 MB). Lookup is O(1).

During the match, the live state is either pulled from a feed or typed in by you (current minute, score, red cards). The dashboard instantly displays probabilities for any open in-game question.

#### 5.9.4 State multipliers (empirical starting values)

Calibrate against historical data; these are sensible priors:

| State                                        | λ multiplier (team)             |
|----------------------------------------------|---------------------------------|
| Team leading by 1                             | × 0.85 (opponent × 1.20)        |
| Team leading by 2+                            | × 0.70 (opponent × 1.30)        |
| Team has 1 red card vs opponent 0             | × 0.65 (opponent × 1.50)        |
| Minutes 1–15 (kickoff phase)                  | × 0.80 (slow openings)          |
| Minutes 76–90+ (late game)                    | × 1.40 (tempo + desperation)    |
| First 5 minutes after a goal                  | × 1.25 (momentum)               |
| Team has 2+ subs remaining, opponent 0        | × 1.10 (freshness)              |

Multipliers stack multiplicatively.

#### 5.9.5 Next-event probability math

Given live state with computed λ_home_remaining and λ_away_remaining (over remaining clock):

```
λ_total = λ_home + λ_away

P(at least one goal in next N minutes)
  = 1 - exp(-λ_total × N / time_remaining)

P(home scores first | a goal occurs)
  = λ_home / λ_total

P(home scores in next N minutes)
  = P(any goal in N min) × P(home | goal)
```

Same structure for corners, cards, offsides with their respective λ.

#### 5.9.6 Volume math: why in-game matters

Under the Cup's additive scoring, each extra in-game submission contributes its own `(field_brier − your_brier) × 100 × multiplier`. If you average +2 points per in-game question (modestly above the field) and add 300 in-game submissions during knockouts (2× multiplier), that's **+1,200 additional points** on top of pre-match.

For context: a typical group-stage pre-match question with a calibrated model might yield +1 to +3 points. So 300 well-played in-game knockout questions ≈ 600–900 calibrated pre-match group-stage questions of equivalent score contribution. **In-game is high-leverage if accuracy holds.**

The downside is symmetric: average −2 in-game points per question costs −1,200 points. So §5.9.7's discipline rules (don't predict in matches you're not watching, etc.) are mandatory, not optional.

#### 5.9.7 What NOT to do in-game

- **Don't predict in matches you're not watching.** State-dependent probabilities require knowing the state including soft signals (momentum, formations, visible fatigue). Score alone is insufficient.
- **Don't chase multiple simultaneous matches.** Group stage often has 2–3 concurrent matches. Pick one, watch it. Others get pre-match coverage only.
- **Don't trade in the last 30 seconds of a question's window.** Information advantage decays toward zero; you're left with execution risk.
- **Don't override the live grid impulsively.** If the grid says 62% and your gut says 75%, ask why. Three legitimate reasons: (a) state input is stale, (b) soft signal not in grid (injury, formation), (c) you're miscalibrated. Reasons (a) and (b) justify override; (c) does not.
- **Don't trade "next 5 minutes" questions after the 88th minute.** Stoppage-time variance is huge and the platform AI is just as confused as you.

---

## 6. System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                       Daily Workflow Engine                      │
└─────────────────────────────────────────────────────────────────┘
            ▲                       ▲                       ▲
            │                       │                       │
   ┌────────┴────────┐    ┌────────┴────────┐    ┌────────┴────────┐
   │   Data Layer    │    │  Model Layer    │    │  Decision Layer │
   ├─────────────────┤    ├─────────────────┤    ├─────────────────┤
   │ FBref           │    │ 1X2/Totals      │    │ Probability     │
   │ Understat       │    │   (Dixon-Coles) │    │   blending      │
   │ Pinnacle        │    │ Corners (Poiss.)│    │ Shrinkage       │
   │ Betfair         │    │ Cards (Poiss.)  │    │ Streamlit       │
   │ ClubElo         │    │ Offsides        │    │   dashboard:    │
   │ FotMob lineups  │    │ Player props    │    │   recommended-p │
   │ Referee DB      │    │ First-event     │    │   per question  │
   └─────────────────┘    └─────────────────┘    └────────┬────────┘
                                                          │
                                                ┌─────────┴────────┐
                                                │  Human submits   │
                                                │  on sportspredict│
                                                │  web UI (slider) │
                                                └─────────┬────────┘
                                  │                       │
                          ┌───────┴────────┐    ┌─────────┴────────┐
                          │   SQLite DB    │    │  Submission log  │
                          │ matches        │    │  + audit trail   │
                          │ questions      │    └──────────────────┘
                          │ predictions    │
                          │ submissions    │
                          │ outcomes       │
                          │ model_versions │
                          └────────────────┘
```

### 6.1 Stack

- **Language:** Python 3.11
- **Env/package manager:** `uv`
- **Modeling:** `scipy.stats`, `statsmodels`, `numpy`, lightweight Bayesian via `pymc` if needed
- **Data:** `pandas`, direct FBref scraping with `requests` + `beautifulsoup4`
- **Storage:** SQLite (single-user, zero ops)
- **UI:** Streamlit dashboard — per-question recommended probability, "drift since last submission" alerts, submission logger (you click "logged" after moving the slider on the website).
- **Notebook:** Jupyter for exploration and post-match analysis
- **Submission:** **manual on sportspredict.com** — no API. See §8.4.

### 6.2 Repository structure

```
probcup/
├── data/
│   ├── raw/              # API/scrape dumps
│   ├── processed/        # Cleaned, joined
│   └── reference/        # Static (team mappings, referee DB)
├── models/
│   ├── match_outcome.py
│   ├── corners.py
│   ├── cards.py
│   ├── offsides.py
│   ├── player_props.py
│   ├── first_event.py
│   ├── compound.py       # Joint BTTS/O2.5 etc. from bivariate Poisson
│   └── base.py           # Abstract Model class
├── ingest/
│   ├── _http.py          # shared throttle + on-disk cache
│   ├── historical.py     # international match results (martj42 CSV)
│   ├── fixtures.py       # WC2026 fixture list + matches table upsert
│   ├── clubelo.py        # club Elo (for player-prop signals)
│   ├── elo.py            # national-team Elo derivation
│   ├── fbref.py          # team match logs (corners, cards, offsides)
│   ├── odds.py           # The Odds API → Pinnacle decimal odds
│   └── lineups.py
├── decision/
│   ├── blend.py          # Combine model + market
│   ├── shrinkage.py      # §9.1 shrinkage gate
│   └── classify.py       # Map a Cup question to a question family + model
├── eval/
│   ├── calibration.py
│   ├── brier.py
│   └── dashboard.py      # Streamlit — recommended-p per question + manual log button
├── notebooks/
└── tests/
```

---

## 7. Data Sources

| Source             | Coverage                                    | Access            | Refresh       | Priority |
|--------------------|---------------------------------------------|-------------------|---------------|----------|
| FBref              | Team & player stats, all top leagues + NTs | Scrape (respect ToS, throttle) | Daily | P0 |
| Understat          | xG, shot quality                            | Scrape            | Daily         | P0 |
| ClubElo            | Team strength ratings                       | Free CSV API      | Daily         | P0 |
| Pinnacle           | Sharp 1X2, totals odds                      | Public scrape     | Hourly pre-match | P0 |
| Betfair Exchange   | Market consensus                            | Public site / API | Hourly        | P1 |
| FotMob             | Probable lineups, in-game stats             | App API           | T-2h pre-match | P1 |
| Transfermarkt      | Referee assignments, player values          | Scrape            | Pre-match      | P2 |
| FIFA.com           | Official squad lists, referee assignments   | Manual            | Weekly         | P2 |
| Twitter/X          | Late team news                              | Manual scan       | T-1h pre-match | P2 |

**ToS reminder:** scrape politely (≥ 2s delays, single thread, cache aggressively). Many sites prohibit bulk automated access — if blocked, fall back to manual collection.

---

## 8. Workflow & Operations

### 8.1 One-time setup (June 10 – June 11)

1. Repo skeleton + SQLite schema.
2. Backfill historical data: last 2 years of top-5 leagues + last 3 years of internationals + last 5 World Cups + 2024 Euros + 2024 Copa América.
3. Backtest each model on historical data; compute Brier score per question family.
4. Calibration check: do 30% predictions actually resolve true 30% of the time? Use isotonic regression to recalibrate if not.
5. Build manual submission dashboard. The system *recommends* a probability; you click to confirm submission on SportsPredict.

### 8.2 Match-day routine (T = kickoff time)

| Time     | Action                                                          |
|----------|-----------------------------------------------------------------|
| T-24h    | Cup questions typically open. Initial pass: read recommended probabilities from dashboard, submit each on the web UI. |
| T-3h     | Refresh Pinnacle/Betfair, update market-blended predictions; re-submit any whose recommendation moved > ~3 percentage points. |
| T-1h     | Check confirmed lineups. Update player-prop predictions; re-submit affected questions. |
| T-30min  | Final review pass on the dashboard's "drift since last submission" list. Submit last updates before kickoff. |
| T+2h     | Log outcomes manually from the platform (or scrape post-match). Compute realized Brier per question. Note any model failures. |

### 8.3 Daily routine (every day)

- **Morning:** review yesterday's results. Update model parameters if there's a clear pattern (e.g., systematic miss on offsides → recalibrate Poisson λ).
- **Midday:** ingest fresh data, refresh team-strength ratings.
- **Evening:** prepare predictions for tomorrow's matches.

### 8.4 Submission protocol — manual only

**There is no public bot API for the Probability Cup** (verified 2026-06-10 — no /developers, no /api docs surfaced, the platform's general Terms forbid bots, and free-to-play prediction tournaments uniformly disallow automated submission to preserve human-skill ranking). Earlier drafts of this PRD briefly assumed an API existed; that was based on a hallucinated WebFetch summary and is rescinded.

The protocol:

1. Dashboard outputs a per-question recommended probability (model + market blend + shrinkage).
2. **You manually move the SportsPredict slider to match** and click submit on the web UI.
3. Logger writes to `submissions` table: question_id, question_family, model_p, market_p, submitted_p, shrinkage_factor, override_reason (if you nudged off the recommendation), submitted_at.

The update-until-kickoff rule (§3.2) still applies — refresh recommendations at T-24h, T-3h, T-30min, and re-submit on the website if the recommendation moved materially. The dashboard should highlight questions whose recommendation drifted since your last submission.

**Why manual:**
- Respects platform ToS — automated submission risks disqualification.
- Keeps a human in the loop — catches catastrophic model bugs before they go in at scale.
- Forces a quick sanity check on every submission, which itself is a small accuracy edge.

**Workflow optimization (the actual edge):**
- Pre-compute probabilities for *all* of tomorrow's matches in batch the night before. The dashboard should make submission a 5-second per-question task (read recommended p, move slider, click).
- Sort questions by leverage: knockout/final questions first (2×/3× multiplier), then group-stage.
- Keep refresh runs cheap so you can iterate at T-24h / T-3h / T-30min without manual replay.

### 8.5 Live (in-game) operations protocol — **VERIFY BEFORE SKIPPING**

> ⚠️ Status uncertain — see §5.9 banner. If live questions exist on the Cup, restore the original live-ops protocol from this section's git history. Original content sketch:
>
> - Pre-load probabilities into dashboard at T-5min, state-input fields visible (minute, score, reds).
> - After every significant event, refresh state inputs; dashboard recomputes via the live grid.
> - Submit within ~30s of question opening; log state at submission, override reason if any.
> - Hard rule: no live submissions on matches you're not actively watching.
> - Cap at 1 active live match at a time.

---

## 9. Probability Blending Logic

For questions where multiple signals exist (model + market), blend:

```python
def blended_probability(model_p, market_p, model_weight=0.4):
    """
    Geometric mean weighting on log-odds. Pulls extreme predictions
    toward the more conservative source.
    """
    model_logit = log(model_p / (1 - model_p))
    market_logit = log(market_p / (1 - market_p))
    blended_logit = model_weight * model_logit + (1 - model_weight) * market_logit
    return 1 / (1 + exp(-blended_logit))
```

**Default weights** (tune via backtest):
- Match outcome: model 30%, market 70% (market is hard to beat here).
- Corners/cards/offsides: model 70%, market 30% (markets thinner, less efficient).
- Player props: model 50%, market 50%.
- No-market questions: model 100% with a shrinkage toward 50% proportional to model uncertainty.

### 9.1 Shrinkage rule for model-only questions

When using model output without a sanity check:
```
final_p = 0.5 + shrinkage_factor * (model_p - 0.5)
```
With `shrinkage_factor = 0.7` until model is validated on ≥ 50 settled questions of that family, then raise to 0.9, then 1.0.

This is insurance against overconfidence in early-tournament submissions. **Caveat under relative scoring:** shrinkage reduces both downside *and* upside vs. the field. If the model is well-calibrated, every percentage point of shrinkage toward 50% leaves points on the table when the crowd is biased away from truth. Re-evaluate the factor weekly using the calibration dashboard (§10.2) and raise aggressively once a family's Brier is consistently sub-field.

---

## 10. Evaluation Framework

### 10.1 Per-prediction tracking

Every submission logs:
- `question_id, question_family, match_id, stage, stage_multiplier, model_p, market_p, submitted_p, outcome, brier_score, field_brier_estimate, points_earned, log_loss, submission_timestamp, was_updated`

`field_brier_estimate` is our own estimate of what the crowd average will be (or, post-hoc, the actual displayed field average if the platform shows it). Used to estimate `points_earned` even before the official leaderboard updates.

### 10.2 Daily dashboard

- Brier score by question family (target: ≤ 0.20)
- Calibration plot (binned predicted probability vs. realized frequency)
- Volume vs. target
- **Running point total** (estimated from our own Brier vs. assumed field Brier of 0.25 as a lower bound; refine once we observe actual field averages)
- Points by stage (group / elimination / final) — confirm late-stage leverage is being captured
- Top 10 best and worst per-question scores — sanity check for catastrophic submissions
- Override log (live mode): each grid-override decision and its realized points

### 10.3 Kill switches

If, after the first 200 settled predictions:
- A question family has Brier > 0.24 → stop using that model, fall back to market-only or 50%.
- Overall calibration error > 8% → apply isotonic recalibration before next submissions.
- A specific model is reliably wrong on direction → flip its sign (rare but happens with bugs).
- A question family's *realized points* per submission < 0 over ≥ 30 settled questions → that model is worse than the crowd, fall back to crowd-following (50% or market-blend with weight = 0).

---

## 11. Timeline & Milestones

| Date         | Milestone                                                   |
|--------------|-------------------------------------------------------------|
| June 10      | PRD finalized. Scoring rules confirmed (relative Brier × stage mult). Submission is manual on sportspredict.com. |
| June 10–11   | MVP: data ingestion + Dixon-Coles match outcome model. Streamlit dashboard with recommended-p per question. |
| June 11      | **Group stage begins.** Manual submission on every Day-1 match. |
| June 12      | Corners + cards Poisson models live. Dashboard "drift since last submission" alerts. |
| June 13      | Offsides + player props + compound (BTTS ∩ O2.5) live. |
| June 14      | Calibration check on first 100+ settled questions. Recalibrate. |
| June 18      | Mid-group-stage retrospective. Adjust model weights, shrinkage. |
| June 27      | Group stage ends. Major model refresh from new World Cup data. Knockouts begin (2× multiplier). |
| June 28 – July 11 | Round of 32 / 16 / QFs. Focus on accuracy — every question is 2× points. |
| July 14      | Semifinals — final model tuning. |
| July 19      | Final (3× multiplier). Last predictions. Tournament closes. |

---

## 12. Risks & Mitigations

| Risk                                              | Impact   | Mitigation                                                         |
|---------------------------------------------------|----------|--------------------------------------------------------------------|
| Misreading the scoring rule                       | Critical | First action item: read [official rules](https://sportspredict.com/probability-cup-terms) and FAQ in browser. Confirm scoring exactly. |
| Overconfident early predictions tanking SMART     | High     | Shrinkage toward 50% until calibration validated.                  |
| Data scraping blocked by source                   | Medium   | Have manual fallback workflows. Cache aggressively.                |
| Burnout (5.5 weeks, ~5 matches/day in group stage)| High     | Build dashboard for fast submission. Don't try to perfect every question. |
| Disqualification via ToS violation                | Critical | Manual submission on sportspredict.com only — no scrapers/bots against the platform itself. One account only, no coordinated play. Re-read Cup rules + Terms weekly. |
| Manual submission throughput is the bottleneck    | High     | Dashboard must make per-question submission a 5-second task. Pre-batch all of tomorrow's recommendations. Sort by leverage (knockout/final first). |
| Missed kickoff cutoff on a question               | Medium   | Dashboard countdown timer + audible alert at T-15min for any question without a submission logged in the current refresh cycle. |
| 48-team format invalidates historical base rates  | Medium   | Use Elo gap as continuous variable rather than format-specific priors. |
| Star player late scratch                          | Low      | Lineup refresh at T-1h; skip player prop if minutes < 45 expected. |
| In-game questions appear mid-tournament (rules change) | Low | §5.9 / §8.5 preserved in PRD; can re-activate Chunk 8 if needed. |

---

## 13. Open Questions

### 13.1 Answered (as of 2026-06-10)

From https://sportspredict.com/probabilitycup/scoring (user pasted into Rules.MD discussion; verified):

1. ✅ **Scoring rule:** Relative Brier: `(field_avg_brier − your_brier) × 100 × stage_multiplier`.
2. ✅ **Scored against outcome AND field:** Both — your Brier vs. outcome, compared to the field's mean Brier.
3. ✅ **Updates allowed:** Yes, until match scheduled start; only final submission counts.
5. ✅ **Per-question deadline:** Kickoff (scheduled start).
6. ✅ **Weighting:** Equal within stage; stage multipliers Group 1×, Elimination 2×, Final 3×.

From Terms of Use + Rules.MD:

7. ✅ **Automation NOT permitted.** Terms explicitly forbid bots/software-assisted methods. Rules.MD reinforces with disqualification for "tampering with the entry process or the operation of the Challenge." **No public API exists.** Submission is manual via slider on sportspredict.com.
8. ✅ **Multi-accounting prohibited** (Terms): "Only one User Account is permitted per person." Coordinated play with others is also forbidden.

### 13.2 Needs verification (claims came from a hallucinated WebFetch summary; user to confirm on the actual site)

4. ⚠️ **Minimum prediction volume for leaderboard eligibility?** Earlier WebFetch summary said "~1,000 expected." Treat as unverified. If unspecified in the actual FAQ, assume no hard minimum.
9. ⚠️ **In-game questions for the Cup?** Earlier WebFetch summary claimed "Markets close before matches start." Treat as unverified. If the Cup *does* support live questions, §5.9 / §8.5 must be reactivated.

### 13.3 Still open (lower priority — answer when convenient)

15. **How exactly is `field_average_brier` computed?** Mean of all submissions on that question? Trimmed mean? Final-submission only or all submissions across the update window? Determines whether late-update strategy matters and whether outlier submissions distort the field.
16. **Is there a per-question Brier delta cap?** Some platforms cap downside (e.g., max −10 points per question). If so, the risk math changes — overconfident leans become safer.
17. **What does "field" mean — all entrants, or eligible entrants only?** If eligibility has any threshold, low-volume entrants may not count toward the average.

---

## 14. Appendix A: Math primer

### A.1 Brier score
For a single binary prediction:
```
Brier = (predicted_probability - actual_outcome)²
```
Outcome is 1 if event occurred, 0 otherwise. Range [0, 1], lower is better. Always-50% gives 0.25.

### A.2 Devigging a 1X2 market

Given decimal odds h, d, a for home/draw/away:
```
raw_p_home = 1 / h
raw_p_draw = 1 / d
raw_p_away = 1 / a
vig = (raw_p_home + raw_p_draw + raw_p_away) - 1
fair_p_home = raw_p_home / (1 + vig)   # similarly for draw, away
```
This is the multiplicative method. More sophisticated: Shin's method or power method, but multiplicative is fine for Pinnacle (~2% vig).

### A.3 Poisson "at least k" formula

For X ~ Poisson(λ):
```
P(X >= 1) = 1 - e^(-λ)
P(X >= 2) = 1 - e^(-λ)(1 + λ)
P(X >= 3) = 1 - e^(-λ)(1 + λ + λ²/2)
```

### A.4 Skellam (Poisson difference) for comparative corner questions

If A ~ Poisson(λ_A), B ~ Poisson(λ_B), independent, then D = A − B follows the Skellam distribution. P(A > B) = P(D > 0). Use `scipy.stats.skellam.sf(0, λ_A, λ_B)`.

---

## 15. Appendix B: First-week implementation checklist

- [x] Read SportsPredict Probability Cup official rules end-to-end (Rules.MD)
- [x] Confirm scoring formula on official scoring page (relative Brier × stage mult)
- [x] Set up Python repo (uv) + SQLite schema
- [ ] Create SportsPredict account, click through one practice match to confirm UX
- [ ] **Verify in-game scope** — observe whether live questions exist (§5.9 / §13.2)
- [ ] **Verify volume guidance** — check FAQ for any minimum-prediction threshold (§13.2)
- [ ] FBref scraper (requests + bs4) for team match logs
- [ ] ClubElo CSV ingestion
- [ ] Pinnacle odds scraper for World Cup matches
- [ ] Dixon-Coles model implementation + backtest on 2022 World Cup
- [ ] Corners Poisson model + backtest
- [ ] Cards Poisson model + backtest
- [ ] Offsides + player-props + first-event + compound (BTTS ∩ O2.5) models
- [ ] Streamlit dashboard: per-question recommended-p, "drift since last submission" alerts, manual-log button
- [ ] Submission logger writing to SQLite (audit trail of what you clicked on the website)
- [ ] Calibration evaluation script
- [ ] Daily routine document (printable checklist)
- [ ] Submit on every Day-1 match (June 11) — manual, model recommendations from dashboard

---

*End of PRD. Iterate after first 100 settled predictions.*
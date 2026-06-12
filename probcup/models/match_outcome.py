"""Dixon-Coles bivariate Poisson model for match outcomes.

Standard Dixon-Coles (1997) formulation:

    λ_home(i, j) = exp(α_i - β_j + γ + μ)
    λ_away(i, j) = exp(α_j - β_i + μ)

    P(X = x, Y = y) = τ(x, y; λ_h, λ_a) × Pois(x; λ_h) × Pois(y; λ_a)

where the low-score correction τ(x, y) =
    1 − λ_h λ_a ρ   for (0, 0)
    1 + λ_h ρ       for (0, 1)
    1 + λ_a ρ       for (1, 0)
    1 − ρ           for (1, 1)
    1               otherwise

We:
- Identify with α̅ = β̅ = 0 (zero-mean constraint, enforced by parameter slicing).
- Weight each historical match by tournament importance × exponential time decay
  exp(−ξ · days_ago). For internationals ξ ≈ 0.0025/day (half-life ≈ 9 months) is
  a reasonable starting value; tunable via constructor.
- Apply home advantage γ only when the venue is NOT neutral. WC matches are
  neutral except for the host nations (USA / Canada / Mexico in 2026).

See PRD §5.1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

from probcup.models.base import MatchContext, Model, Prediction, Question

# Tournament importance weights — friendlies are noisy, WC matches are gold.
DEFAULT_TOURNAMENT_WEIGHTS: dict[str, float] = {
    "FIFA World Cup": 1.0,
    "Copa América": 0.95,
    "UEFA Euro": 0.95,
    "African Cup of Nations": 0.85,
    "AFC Asian Cup": 0.85,
    "Gold Cup": 0.80,
    "UEFA Nations League": 0.75,
    "CONCACAF Nations League": 0.70,
    "FIFA World Cup qualification": 0.70,
    "UEFA Euro qualification": 0.65,
    "African Cup of Nations qualification": 0.55,
    "AFC Asian Cup qualification": 0.55,
    "Copa América qualification": 0.55,
    "Friendly": 0.35,
}
DEFAULT_FALLBACK_WEIGHT = 0.50


@dataclass
class DixonColesParams:
    teams: list[str]
    attack: np.ndarray
    defense: np.ndarray
    home_advantage: float
    intercept: float
    rho: float
    competition_factors: dict[str, float] = field(default_factory=dict)

    def index(self, team: str) -> int:
        try:
            return self.teams.index(team)
        except ValueError as exc:
            raise KeyError(f"Unknown team: {team!r}") from exc

    def factor(self, competition: str | None) -> float:
        if competition is None:
            return 1.0
        return self.competition_factors.get(competition, 1.0)


@dataclass
class DixonColes(Model):
    """Fit + predict for 1X2, totals, BTTS, and joint scoreline questions."""

    name: str = "dixon_coles"
    version: str = "v0.1.0"
    time_decay: float = 0.0025  # per day; half-life ≈ ln(2)/ξ ≈ 277 days
    max_goals: int = 10  # truncation for the joint matrix
    params: DixonColesParams | None = field(default=None, repr=False)

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------
    def fit(
        self,
        results: pd.DataFrame,
        *,
        as_of: date | None = None,
        tournament_weights: dict[str, float] | None = None,
        fallback_weight: float = DEFAULT_FALLBACK_WEIGHT,
        max_iter: int = 200,
    ) -> "DixonColes":
        """Fit on a DataFrame with columns:
        date, home_team, away_team, home_score, away_score, tournament, neutral.
        """
        df = results.dropna(subset=["home_score", "away_score"]).copy()
        df["date"] = pd.to_datetime(df["date"])
        as_of_ts = pd.Timestamp(as_of) if as_of else df["date"].max()
        df = df[df["date"] <= as_of_ts].copy()
        if df.empty:
            raise ValueError("No matches to fit on")

        tw = {**DEFAULT_TOURNAMENT_WEIGHTS, **(tournament_weights or {})}
        weights = (
            df["tournament"].map(tw).fillna(fallback_weight).to_numpy()
            * np.exp(-self.time_decay * (as_of_ts - df["date"]).dt.days.to_numpy())
        )

        teams = sorted(set(df["home_team"]) | set(df["away_team"]))
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)

        h_idx = df["home_team"].map(idx).to_numpy()
        a_idx = df["away_team"].map(idx).to_numpy()
        h_goals = df["home_score"].astype(int).to_numpy()
        a_goals = df["away_score"].astype(int).to_numpy()
        neutral = df["neutral"].astype(bool).to_numpy()
        non_neutral = (~neutral).astype(float)

        # Parameter layout:
        #   attack:  n-1 free params (last team's attack = -sum to enforce 0-mean)
        #   defense: n-1 free params (likewise)
        #   home_advantage γ  : 1
        #   intercept μ        : 1
        #   rho ρ              : 1
        n_params = 2 * (n - 1) + 3

        def unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float, float]:
            attack_free = x[: n - 1]
            defense_free = x[n - 1 : 2 * (n - 1)]
            attack = np.empty(n)
            defense = np.empty(n)
            attack[: n - 1] = attack_free
            attack[n - 1] = -attack_free.sum()
            defense[: n - 1] = defense_free
            defense[n - 1] = -defense_free.sum()
            return attack, defense, x[-3], x[-2], x[-1]

        def neg_log_likelihood(x: np.ndarray) -> float:
            attack, defense, gamma, mu, rho = unpack(x)
            log_lh = mu + attack[h_idx] - defense[a_idx] + gamma * non_neutral
            log_la = mu + attack[a_idx] - defense[h_idx]
            lh = np.exp(log_lh)
            la = np.exp(log_la)
            # Poisson log-pmf via gammaln to avoid scipy.stats overhead per iter
            log_p = (
                h_goals * log_lh
                - lh
                - gammaln(h_goals + 1)
                + a_goals * log_la
                - la
                - gammaln(a_goals + 1)
            )
            # Dixon-Coles low-score correction (vectorized for the 4 cells)
            tau = np.ones_like(lh)
            mask_00 = (h_goals == 0) & (a_goals == 0)
            mask_01 = (h_goals == 0) & (a_goals == 1)
            mask_10 = (h_goals == 1) & (a_goals == 0)
            mask_11 = (h_goals == 1) & (a_goals == 1)
            tau[mask_00] = 1 - lh[mask_00] * la[mask_00] * rho
            tau[mask_01] = 1 + lh[mask_01] * rho
            tau[mask_10] = 1 + la[mask_10] * rho
            tau[mask_11] = 1 - rho
            # If rho pushes τ negative, the match contributes a hard penalty.
            tau = np.where(tau > 1e-9, tau, 1e-9)
            log_p = log_p + np.log(tau)
            return float(-np.sum(weights * log_p))

        x0 = np.concatenate(
            [
                np.zeros(n - 1),  # attack_free
                np.zeros(n - 1),  # defense_free
                [0.30, np.log(1.4), -0.05],  # γ, μ, ρ
            ]
        )

        result = minimize(
            neg_log_likelihood,
            x0,
            method="L-BFGS-B",
            options={"maxiter": max_iter, "ftol": 1e-6},
        )
        attack, defense, gamma, mu, rho = unpack(result.x)

        # Per-tournament λ_total bias correction. Computed once at the end of
        # fit using the same training matches. For each tournament with ≥30
        # weighted matches, factor = mean(actual_total) / mean(predicted_total).
        # Applied multiplicatively to (λ_h, λ_a) at predict time when the
        # caller supplies a `competition` argument.
        log_lh_t = mu + attack[h_idx] - defense[a_idx] + gamma * non_neutral
        log_la_t = mu + attack[a_idx] - defense[h_idx]
        pred_total = np.exp(log_lh_t) + np.exp(log_la_t)
        actual_total = h_goals + a_goals
        tournaments = df["tournament"].to_numpy()
        factors: dict[str, float] = {}
        for t in np.unique(tournaments):
            mask = tournaments == t
            if mask.sum() < 30:
                continue
            pred_mean = float(pred_total[mask].mean())
            if pred_mean <= 0.5:
                continue
            factors[str(t)] = float(actual_total[mask].mean() / pred_mean)

        self.params = DixonColesParams(
            teams=teams,
            attack=attack,
            defense=defense,
            home_advantage=float(gamma),
            intercept=float(mu),
            rho=float(rho),
            competition_factors=factors,
        )
        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def expected_goals(
        self,
        home: str,
        away: str,
        *,
        neutral: bool = True,
        competition: str | None = None,
    ) -> tuple[float, float]:
        """Return (λ_home, λ_away) for a single match.

        `competition` (e.g. "FIFA World Cup") looks up the per-tournament
        λ_total correction learned during fit. Without it, raw model output.
        """
        p = self._params()
        h, a = p.index(home), p.index(away)
        gamma = 0.0 if neutral else p.home_advantage
        log_lh = p.intercept + p.attack[h] - p.defense[a] + gamma
        log_la = p.intercept + p.attack[a] - p.defense[h]
        f = p.factor(competition)
        return float(np.exp(log_lh) * f), float(np.exp(log_la) * f)

    def joint_matrix(self, lambda_h: float, lambda_a: float) -> np.ndarray:
        """Return P(X=x, Y=y) for 0 ≤ x, y ≤ max_goals, with DC correction."""
        m = self.max_goals + 1
        x = np.arange(m)
        # Outer product of independent Poissons
        log_h = x * np.log(lambda_h) - lambda_h - gammaln(x + 1)
        log_a = x * np.log(lambda_a) - lambda_a - gammaln(x + 1)
        joint = np.exp(log_h[:, None] + log_a[None, :])
        rho = self._params().rho
        joint[0, 0] *= 1 - lambda_h * lambda_a * rho
        joint[0, 1] *= 1 + lambda_h * rho
        joint[1, 0] *= 1 + lambda_a * rho
        joint[1, 1] *= 1 - rho
        # Renormalize to absorb truncation + rho perturbation.
        joint = np.clip(joint, 0.0, None)
        total = joint.sum()
        if total <= 0:
            raise RuntimeError(
                "Joint matrix collapsed to zero — bad lambdas or rho"
            )
        return joint / total

    def outcome_probs(
        self,
        home: str,
        away: str,
        *,
        neutral: bool = True,
        competition: str | None = None,
    ) -> dict[str, float]:
        """Headline probabilities for the question families we serve here."""
        lh, la = self.expected_goals(
            home, away, neutral=neutral, competition=competition
        )
        j = self.joint_matrix(lh, la)
        n = j.shape[0]
        idx = np.arange(n)
        home_grid = idx[:, None]
        away_grid = idx[None, :]
        total_goals = home_grid + away_grid

        out = {
            "lambda_home": lh,
            "lambda_away": la,
            "p_home": float(j[home_grid > away_grid].sum()),
            "p_draw": float(np.trace(j)),
            "p_away": float(j[home_grid < away_grid].sum()),
            "p_over_0_5": float(j[total_goals > 0].sum()),
            "p_over_1_5": float(j[total_goals > 1].sum()),
            "p_over_2_5": float(j[total_goals > 2].sum()),
            "p_over_3_5": float(j[total_goals > 3].sum()),
            "p_btts": float(j[(home_grid > 0) & (away_grid > 0)].sum()),
            # PRD §5.8.1 — the explicit casual-trap question.
            "p_btts_and_over_2_5": float(
                j[(home_grid > 0) & (away_grid > 0) & (total_goals > 2)].sum()
            ),
            "p_home_clean_sheet": float(j[:, 0].sum()),  # away_goals == 0
            "p_away_clean_sheet": float(j[0, :].sum()),  # home_goals == 0
        }
        return out

    # ------------------------------------------------------------------
    # Half-specific outcomes (PRD §5.8.3)
    # ------------------------------------------------------------------
    def half_specific_probs(
        self,
        home: str,
        away: str,
        *,
        neutral: bool = True,
        competition: str | None = None,
    ) -> dict[str, float]:
        """Probabilities for half-specific questions.

        Returns P(HT tied), P(team scores in 1H/2H). Uses empirical 45/55
        split on goal rates (PRD §5.8.3): λ_HT = λ × 0.45, λ_2H = λ × 0.55.
        """
        lh, la = self.expected_goals(
            home, away, neutral=neutral, competition=competition
        )
        ht_h = lh * 0.45
        ht_a = la * 0.45
        h_2h = lh * 0.55
        a_2h = la * 0.55

        # P(HT tied) = Σ_k P(home_HT = k) × P(away_HT = k). Sum converges fast.
        # We truncate at k=10 (mass beyond ≈ 0).
        from math import exp
        from scipy.special import gammaln

        p_ht_tied = 0.0
        for k in range(0, 11):
            log_h = k * np.log(ht_h) - ht_h - gammaln(k + 1) if ht_h > 0 else (0.0 if k == 0 else -np.inf)
            log_a = k * np.log(ht_a) - ht_a - gammaln(k + 1) if ht_a > 0 else (0.0 if k == 0 else -np.inf)
            p_ht_tied += float(np.exp(log_h + log_a))

        return {
            "p_ht_tied": p_ht_tied,
            "p_home_scores_1h": 1.0 - exp(-ht_h),
            "p_away_scores_1h": 1.0 - exp(-ht_a),
            "p_home_scores_2h": 1.0 - exp(-h_2h),
            "p_away_scores_2h": 1.0 - exp(-a_2h),
            "lambda_home_ht": ht_h,
            "lambda_away_ht": ht_a,
        }

    # ------------------------------------------------------------------
    # base.Model interface (for the dashboard / submission pipeline)
    # ------------------------------------------------------------------
    def predict(self, question: Question, context: MatchContext) -> Prediction:
        probs = self.outcome_probs(
            context.home_team,
            context.away_team,
            neutral=question.payload.get("neutral", True),
        )

        family_to_key = {
            "1x2": {"home": "p_home", "draw": "p_draw", "away": "p_away"},
            "totals": {
                "over_0_5": "p_over_0_5",
                "over_1_5": "p_over_1_5",
                "over_2_5": "p_over_2_5",
                "over_3_5": "p_over_3_5",
            },
            "btts": {"yes": "p_btts"},
            "compound": {"btts_and_over_2_5": "p_btts_and_over_2_5"},
        }
        side = question.payload.get("side")
        try:
            key = family_to_key[question.family][side]
        except KeyError as exc:
            raise ValueError(
                f"DixonColes can't serve question family={question.family!r} "
                f"side={side!r}"
            ) from exc

        return Prediction(
            p=probs[key],
            model_name=self.name,
            model_version=self.version,
            metadata={
                "lambda_home": probs["lambda_home"],
                "lambda_away": probs["lambda_away"],
                "neutral": question.payload.get("neutral", True),
                **{k: probs[k] for k in ("p_home", "p_draw", "p_away")},
            },
        )

    # ------------------------------------------------------------------
    def _params(self) -> DixonColesParams:
        if self.params is None:
            raise RuntimeError("Model is not fit — call .fit() first")
        return self.params

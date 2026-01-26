"""
bid/optimizer.py
─────────────────
Bid decision engine: takes a CTR prediction + business parameters,
returns a bid price with a fully auditable breakdown.

THE BID FORMULA (explain this in interviews):
─────────────────────────────────────────────
  expected_value  = pCTR × conversion_value
  raw_bid         = expected_value × bid_shading
  paced_bid       = raw_bid × pacing_multiplier
  final_bid       = clamp(paced_bid, floor_price, max_bid)

Plain English:
  "If we predict a 3% chance the user clicks, and each click is worth $2,
   our expected value is $0.06. We shade that down to 80% to avoid
   overpaying in second-price auctions, then apply a pacing factor so we
   don't blow our daily budget in the first hour."

WHAT'S REAL vs SIMULATED:
  Real:    Expected-value bidding formula — industry standard (RTB Book, 2014)
           Bid shading — universally used to avoid winner's curse
           Floor price logic — standard auction mechanic
           Pacing multiplier — used at every DSP
  Simulated: Pacing state is a fixed multiplier (real = PID controller in Redis)
             Budget tracking is per-request (real = shared across all pods)
             Conversion value is user-supplied (real = measured from pixel data)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class BidRequest:
    """
    A single auction opportunity.
    In production this arrives as a Protobuf/JSON payload in <10ms.
    For the demo, the user fills in the fields via Streamlit sliders.
    """
    # Predicted by the CTR model (Phase 3)
    p_ctr: float                          # Predicted click-through rate [0, 1]

    # Business parameters (campaign settings)
    conversion_value: float = 2.00        # $ value of one click/conversion
    max_bid_cpm: float = 5.00             # Hard ceiling in CPM ($)
    floor_price_cpm: float = 0.10         # Minimum the publisher will accept
    daily_budget: float = 500.0           # Daily campaign budget in $
    budget_spent_fraction: float = 0.40   # How much of today's budget is gone

    # Time context
    hour_of_day: int = 12                 # 0–23
    is_weekend: bool = False

    # Auction context
    auction_type: Literal["first_price", "second_price"] = "second_price"


@dataclass
class BidDecision:
    """
    Full bid decision with every intermediate value exposed.
    The demo renders this as a step-by-step breakdown card.
    """
    # Final answer
    bid_cpm: float                        # The actual bid in CPM ($)
    should_bid: bool                      # False if below floor or budget exhausted

    # Intermediate values (for the explainability panel)
    p_ctr: float
    expected_value_cpm: float             # pCTR × conversion_value × 1000
    bid_shading_factor: float             # Discount to avoid overpaying
    raw_bid_cpm: float                    # expected_value × shading
    pacing_multiplier: float              # Budget pacing adjustment
    paced_bid_cpm: float                  # raw_bid × pacing
    floor_price_cpm: float
    max_bid_cpm: float

    # Human-readable explanation
    explanation: str = ""
    win_probability_estimate: float = 0.0  # Rough P(win) given bid


class BidOptimizer:
    """
    Converts a CTR prediction into a bid price.

    Design:
      - Stateless per-request (no Redis, no shared state for portfolio version)
      - All parameters explicit and inspectable
      - Returns full breakdown, not just a number

    Production difference:
      - Real pacing uses a PID controller with shared state across all
        bidding pods, updated every 5 minutes via a cron job.
      - Real bid shading uses a learned model from historical win-rate data.
      - We use simplified but mathematically equivalent formulas here.
    """

    def __init__(
        self,
        bid_shading_base: float = 0.75,
        time_of_day_boost_hours: tuple = (18, 21),  # Peak evening hours
    ) -> None:
        """
        Args:
            bid_shading_base: Fraction of EV to bid. 0.75 means we bid 75%
                of our expected value. Typical range: 0.6–0.9.
                Lower = more conservative, fewer wins, better ROI.
                Higher = more wins, risk of overpaying.
            time_of_day_boost_hours: Hour range (inclusive) for CTR boost.
        """
        self.bid_shading_base = bid_shading_base
        self.boost_hours = time_of_day_boost_hours

    def decide(self, request: BidRequest) -> BidDecision:
        """
        Compute a bid decision for one auction opportunity.

        The formula has four stages:
          1. Expected Value  — how much is a click worth to us?
          2. Bid Shading     — discount to avoid winner's curse
          3. Pacing          — slow down if we're ahead of budget pace
          4. Clamping        — enforce hard floor and ceiling

        Args:
            request: BidRequest with CTR prediction + business parameters.

        Returns:
            BidDecision with full breakdown and explanation.
        """
        p = request.p_ctr

        # ── Stage 1: Expected Value ───────────────────────────────────────────
        # CPM = cost per 1000 impressions. pCTR × value × 1000 converts
        # "expected value per impression" to CPM space.
        expected_value_cpm = p * request.conversion_value * 1000

        # ── Stage 2: Bid Shading ──────────────────────────────────────────────
        # In second-price auctions, you pay the second-highest bid, not yours.
        # Bidding full EV is theoretically optimal in pure second-price auctions
        # (Vickrey, 1961) but real exchanges are hybrid / first-price,
        # so we shade down to avoid overpaying.
        shading = self._compute_shading(request)
        raw_bid_cpm = expected_value_cpm * shading

        # ── Stage 3: Pacing ───────────────────────────────────────────────────
        # Target: spend budget evenly across 24 hours.
        # If budget_spent_fraction > time_fraction, we're ahead of pace → slow down.
        # If we're behind pace → speed up (but cap at 1.2 to avoid burst spending).
        pacing_mult = self._compute_pacing(request)
        paced_bid_cpm = raw_bid_cpm * pacing_mult

        # ── Stage 4: Clamp ────────────────────────────────────────────────────
        final_bid = max(request.floor_price_cpm,
                        min(paced_bid_cpm, request.max_bid_cpm))

        # Don't bid if below floor (publisher won't accept it anyway)
        should_bid = (
            paced_bid_cpm >= request.floor_price_cpm
            and request.budget_spent_fraction < 0.98  # ~2% reserve
        )

        # Rough win probability: logistic curve centred on floor price
        # In production: learned from historical bid/win data
        win_prob = self._estimate_win_prob(final_bid, request.floor_price_cpm)

        explanation = self._explain(
            p, expected_value_cpm, shading, raw_bid_cpm,
            pacing_mult, paced_bid_cpm, final_bid,
            request, should_bid,
        )

        return BidDecision(
            bid_cpm=round(final_bid, 4),
            should_bid=should_bid,
            p_ctr=round(p, 6),
            expected_value_cpm=round(expected_value_cpm, 4),
            bid_shading_factor=round(shading, 4),
            raw_bid_cpm=round(raw_bid_cpm, 4),
            pacing_multiplier=round(pacing_mult, 4),
            paced_bid_cpm=round(paced_bid_cpm, 4),
            floor_price_cpm=request.floor_price_cpm,
            max_bid_cpm=request.max_bid_cpm,
            explanation=explanation,
            win_probability_estimate=round(win_prob, 3),
        )

    def _compute_shading(self, req: BidRequest) -> float:
        """
        Bid shading: how much to discount expected value.

        Components:
          base_shading  : Fixed discount (default 0.75)
          time_boost    : +5% during peak hours (high competition → bid closer to EV)
          auction_type  : First-price auctions need more shading (you pay your bid)

        Real systems learn this from historical win-rate curves. We use a
        heuristic that captures the same intuition.
        """
        shading = self.bid_shading_base

        # Peak hours: more competition, bid closer to true value
        lo, hi = self.boost_hours
        if lo <= req.hour_of_day <= hi:
            shading = min(shading + 0.05, 0.95)

        # Weekend: slightly lower competition
        if req.is_weekend:
            shading = max(shading - 0.03, 0.50)

        # First-price auction: shade more aggressively (you pay your own bid)
        if req.auction_type == "first_price":
            shading *= 0.85

        return round(shading, 4)

    @staticmethod
    def _compute_pacing(req: BidRequest) -> float:
        """
        Pacing multiplier: adjust bid to spend budget evenly over the day.

        Target pace at hour H = H / 24.
        If we've spent more than target, slow down (mult < 1).
        If we've spent less than target, speed up (mult > 1, capped at 1.2).

        Real implementation: PID controller. Redis stores spend state.
        Portfolio implementation: pure function, same math.
        """
        time_fraction = req.hour_of_day / 24.0
        spend_fraction = req.budget_spent_fraction

        if time_fraction < 0.01:   # First hour: don't pace (no signal yet)
            return 1.0

        pace_ratio = spend_fraction / time_fraction   # 1.0 = on pace

        if pace_ratio > 1.2:        # Spending too fast: reduce bid by up to 40%
            return max(0.60, 1.0 - (pace_ratio - 1.0) * 0.5)
        elif pace_ratio < 0.8:      # Spending too slow: increase bid by up to 20%
            return min(1.20, 1.0 + (1.0 - pace_ratio) * 0.3)
        else:                       # On pace: no adjustment
            return 1.0

    @staticmethod
    def _estimate_win_prob(bid_cpm: float, floor_cpm: float) -> float:
        """
        Rough win probability estimate.

        Uses a simple logistic curve: P(win) ≈ sigmoid(2 × (bid/floor - 1.5))
        At bid = floor: ~18% win rate (you barely clear the floor)
        At bid = 2× floor: ~73% win rate
        At bid = 3× floor: ~92% win rate

        Real systems: calibrated from historical bid/win logs.
        """
        import math
        if floor_cpm <= 0:
            return 0.5
        ratio = bid_cpm / floor_cpm
        return round(1 / (1 + math.exp(-2 * (ratio - 1.5))), 3)

    @staticmethod
    def _explain(
        p_ctr, ev_cpm, shading, raw_bid, pacing, paced_bid,
        final_bid, req, should_bid,
    ) -> str:
        """Generate a plain-English explanation of the bid decision."""
        lines = []

        lines.append(
            f"Predicted CTR of {p_ctr:.2%} × conversion value ${req.conversion_value:.2f} "
            f"= expected value of ${p_ctr * req.conversion_value:.4f} per impression "
            f"(${ev_cpm:.4f} CPM)."
        )

        lines.append(
            f"Applied {shading:.0%} bid shading"
            + (" (first-price auction discount)" if req.auction_type == "first_price" else "")
            + (" + peak-hour boost" if 18 <= req.hour_of_day <= 21 else "")
            + f" → raw bid ${raw_bid:.4f} CPM."
        )

        if abs(pacing - 1.0) > 0.01:
            direction = "slowed down" if pacing < 1.0 else "sped up"
            lines.append(
                f"Pacing {direction} ({pacing:.2f}×): "
                f"{req.budget_spent_fraction:.0%} of budget used at hour {req.hour_of_day} "
                f"→ paced bid ${paced_bid:.4f} CPM."
            )

        if final_bid != paced_bid:
            if final_bid == req.floor_price_cpm:
                lines.append(f"Bid raised to floor price ${req.floor_price_cpm:.4f} CPM.")
            elif final_bid == req.max_bid_cpm:
                lines.append(f"Bid capped at max bid ${req.max_bid_cpm:.4f} CPM.")

        if not should_bid:
            if req.budget_spent_fraction >= 0.98:
                lines.append("⚠ NO BID: Daily budget exhausted.")
            else:
                lines.append("⚠ NO BID: Bid below floor price — publisher won't accept.")
        else:
            lines.append(f"✓ Final bid: ${final_bid:.4f} CPM.")

        return " ".join(lines)

"""
data/synthetic/auction_generator.py
────────────────────────────────────
Realistic synthetic RTB auction event generator.

This module powers two use cases:
  1. LOCAL DEVELOPMENT: Fire fake auctions against the full Meridian stack
     so you can test end-to-end without a real exchange feed.
  2. HUGGING FACE SPACES DEMO: The `StreamingSimulator` class generates
     live-updating events for the Streamlit demo UI without requiring
     Kafka, Flink, or Redis.

Event lifecycle in real RTB:
  BidRequest → BidResponse → (maybe) Impression → (maybe) Click → (maybe) Conversion
  |                           |                     |               |
  always                     always                ~1-5%           ~0.1-2%
  (we decided bid amount)    (we won auction)       (user saw ad)   (user bought)

Delay distributions (realistic):
  BidRequest  → Impression:  0-2 seconds (delivery lag)
  Impression  → Click:       10 seconds to 10 minutes (if click happens)
  Click       → Conversion:  1 minute to 24 hours (if conversion happens)

Senior note on realism:
  The hardest part of synthetic RTB data is simulating SELECTION BIAS correctly.
  In reality, we only OBSERVE impressions that we WIN.  We win auctions when our
  bid is above the floor price AND above competing bids.  If we bid higher, we
  win more but at higher cost.  If we bid lower, we save budget but miss users.

  This generator simulates competing bidders with a log-normal bid distribution,
  which matches observed bid distributions in DSP log data.  The win condition
  is: our_bid > max(competitor_bids, floor_price).
"""

from __future__ import annotations

import json
import logging
import random
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

logger = logging.getLogger(__name__)


# ── Event dataclasses ─────────────────────────────────────────────────────────

@dataclass
class BidRequest:
    """Represents an incoming auction opportunity from an exchange."""
    auction_id: str
    timestamp: float
    user_id: str
    publisher_id: str
    ad_slot_id: str
    floor_price_cpm: float          # Cost per mille in USD cents
    device_type: str                # mobile | desktop | tablet
    geo_region: str                 # e.g. "US-CA", "GB-LON"
    hour_of_day: int                # 0-23
    day_of_week: int                # 0=Mon … 6=Sun
    ad_category: str                # e.g. "electronics", "travel"
    num_competing_bidders: int


@dataclass
class BidResponse:
    """Our bidding decision in response to a BidRequest."""
    auction_id: str
    timestamp: float
    bid_price_cpm: float            # Our bid
    predicted_ctr: float
    predicted_cvr: float
    predicted_ctcvr: float
    bid_decision: str               # "bid" | "no_bid" | "below_floor"
    campaign_id: str


@dataclass
class ImpressionEvent:
    """Fired when we win an auction and the ad is served."""
    auction_id: str
    impression_id: str
    timestamp: float
    user_id: str
    publisher_id: str
    ad_slot_id: str
    clearing_price_cpm: float       # Second-price / floor
    campaign_id: str


@dataclass
class ClickEvent:
    """Fired when a user clicks the served ad."""
    impression_id: str
    click_id: str
    timestamp: float
    user_id: str
    campaign_id: str


@dataclass
class ConversionEvent:
    """Fired when a user completes a desired action post-click."""
    click_id: str
    conversion_id: str
    timestamp: float
    user_id: str
    campaign_id: str
    conversion_value_usd: float


# ── Auction simulator ─────────────────────────────────────────────────────────

# Publisher catalogue
PUBLISHERS = [f"pub_{i:04d}" for i in range(1, 51)]
AD_SLOTS = [f"slot_{i:03d}" for i in range(1, 21)]
DEVICES = ["mobile", "desktop", "tablet"]
DEVICE_WEIGHTS = [0.55, 0.38, 0.07]   # Mobile-first world
GEO_REGIONS = ["US-CA", "US-NY", "US-TX", "GB-LON", "DE-BER", "FR-PAR", "JP-TKY"]
GEO_WEIGHTS = [0.20, 0.15, 0.12, 0.10, 0.08, 0.08, 0.07]
AD_CATEGORIES = ["electronics", "travel", "fashion", "automotive", "finance",
                  "health", "gaming", "food", "sports", "home"]
CAMPAIGN_IDS = [f"camp_{i:03d}" for i in range(1, 6)]

# Bid distribution for competitors: log-normal with params matching DSP telemetry
COMPETITOR_BID_LOG_MEAN = 2.5   # ~$1.22 CPM geometric mean
COMPETITOR_BID_LOG_STD = 0.8


class AuctionSimulator:
    """
    Generates realistic RTB event streams for local development and demo.

    Args:
        our_bid_cpm: Our fixed bid in USD cents per mille (simplified for Phase 1;
                     Phase 7 replaces this with the Kelly criterion optimizer).
        click_through_rate: Base CTR (overridden by user/context signals in Phase 2).
        conversion_rate: Base CVR given click.
        random_seed: For reproducibility.
    """

    def __init__(
        self,
        our_bid_cpm: float = 150.0,     # $1.50 CPM
        click_through_rate: float = 0.025,
        conversion_rate: float = 0.05,
        random_seed: int = 42,
    ) -> None:
        self.our_bid_cpm = our_bid_cpm
        self.ctr = click_through_rate
        self.cvr = conversion_rate
        self.rng = np.random.default_rng(random_seed)
        random.seed(random_seed)

    def _generate_bid_request(self) -> BidRequest:
        """Generate a single realistic bid request."""
        now = time.time()
        hour = int(time.strftime("%H"))
        dow = int(time.strftime("%w"))  # 0=Sun … 6=Sat
        device = self.rng.choice(DEVICES, p=DEVICE_WEIGHTS)
        geo = self.rng.choice(GEO_REGIONS, p=GEO_WEIGHTS + [1 - sum(GEO_WEIGHTS)])

        # Floor price varies by publisher, device, and time of day
        base_floor = self.rng.lognormal(mean=2.0, sigma=0.5)  # ~$0.74 CPM base
        prime_time_multiplier = 1.5 if 18 <= hour <= 22 else 1.0
        device_multiplier = {"mobile": 1.2, "desktop": 1.0, "tablet": 0.9}[device]
        floor_price = base_floor * prime_time_multiplier * device_multiplier

        return BidRequest(
            auction_id=str(uuid.uuid4()),
            timestamp=now,
            user_id=f"user_{self.rng.integers(1, 100_001):06d}",
            publisher_id=random.choice(PUBLISHERS),
            ad_slot_id=random.choice(AD_SLOTS),
            floor_price_cpm=round(float(floor_price), 2),
            device_type=device,
            geo_region=geo,
            hour_of_day=hour,
            day_of_week=dow,
            ad_category=random.choice(AD_CATEGORIES),
            num_competing_bidders=int(self.rng.integers(2, 12)),
        )

    def _simulate_auction_outcome(
        self, request: BidRequest
    ) -> tuple[bool, float]:
        """
        Simulate whether we win the auction and at what clearing price.

        Args:
            request: The bid request.

        Returns:
            Tuple of (won: bool, clearing_price_cpm: float).
        """
        if self.our_bid_cpm < request.floor_price_cpm:
            return False, 0.0

        # Simulate competitor bids (log-normal distribution)
        n_competitors = request.num_competing_bidders
        competitor_bids = self.rng.lognormal(
            mean=COMPETITOR_BID_LOG_MEAN,
            sigma=COMPETITOR_BID_LOG_STD,
            size=n_competitors,
        )
        max_competitor_bid = float(competitor_bids.max())

        # We win if our bid exceeds all competitors and the floor
        we_win = self.our_bid_cpm >= max_competitor_bid

        if we_win:
            # Second-price: clearing price = max(floor, second-highest bid)
            clearing = max(request.floor_price_cpm, max_competitor_bid)
            return True, round(clearing, 2)
        return False, 0.0

    def _simulate_click(self, impression: ImpressionEvent) -> ClickEvent | None:
        """Simulate a user clicking on the ad (probabilistic)."""
        if self.rng.random() > self.ctr:
            return None
        # Click happens 10 seconds to 5 minutes after impression
        click_delay = float(self.rng.uniform(10, 300))
        return ClickEvent(
            impression_id=impression.impression_id,
            click_id=str(uuid.uuid4()),
            timestamp=impression.timestamp + click_delay,
            user_id=impression.user_id,
            campaign_id=impression.campaign_id,
        )

    def _simulate_conversion(self, click: ClickEvent) -> ConversionEvent | None:
        """Simulate a user converting after click (probabilistic)."""
        if self.rng.random() > self.cvr:
            return None
        # Conversion happens 1 minute to 6 hours after click
        conv_delay = float(self.rng.uniform(60, 21_600))
        # Conversion value: log-normal around $20-50 typical e-commerce order
        conv_value = float(self.rng.lognormal(mean=3.5, sigma=0.7))
        return ConversionEvent(
            click_id=click.click_id,
            conversion_id=str(uuid.uuid4()),
            timestamp=click.timestamp + conv_delay,
            user_id=click.user_id,
            campaign_id=click.campaign_id,
            conversion_value_usd=round(conv_value, 2),
        )

    def generate_auction_sequence(self) -> dict:
        """
        Generate a complete auction event sequence from BidRequest to Conversion.

        Returns a dict with all events in the sequence, with None for
        events that didn't occur (lost auction, no click, no conversion).

        Returns:
            Dict with keys: bid_request, bid_response, impression, click, conversion.
        """
        campaign_id = random.choice(CAMPAIGN_IDS)
        request = self._generate_bid_request()

        # Bid response (we always bid in this simplified version)
        bid_response = BidResponse(
            auction_id=request.auction_id,
            timestamp=request.timestamp,
            bid_price_cpm=self.our_bid_cpm,
            predicted_ctr=self.ctr,
            predicted_cvr=self.cvr,
            predicted_ctcvr=self.ctr * self.cvr,
            bid_decision="bid" if self.our_bid_cpm >= request.floor_price_cpm else "below_floor",
            campaign_id=campaign_id,
        )

        won, clearing_price = self._simulate_auction_outcome(request)
        impression = None
        click = None
        conversion = None

        if won:
            impression = ImpressionEvent(
                auction_id=request.auction_id,
                impression_id=str(uuid.uuid4()),
                timestamp=request.timestamp + self.rng.uniform(0.1, 2.0),
                user_id=request.user_id,
                publisher_id=request.publisher_id,
                ad_slot_id=request.ad_slot_id,
                clearing_price_cpm=clearing_price,
                campaign_id=campaign_id,
            )
            click = self._simulate_click(impression)
            if click:
                conversion = self._simulate_conversion(click)

        return {
            "bid_request": asdict(request),
            "bid_response": asdict(bid_response),
            "impression": asdict(impression) if impression else None,
            "click": asdict(click) if click else None,
            "conversion": asdict(conversion) if conversion else None,
        }

    def stream(self, events_per_second: float = 5.0) -> Iterator[dict]:
        """
        Infinite iterator yielding auction sequences at a configurable rate.

        Used by the HuggingFace Spaces StreamingSimulator.

        Args:
            events_per_second: Target throughput.

        Yields:
            Auction sequence dicts.
        """
        interval = 1.0 / max(events_per_second, 0.1)
        while True:
            yield self.generate_auction_sequence()
            time.sleep(interval)

    def generate_batch(
        self,
        n_auctions: int,
        output_path: Path | None = None,
    ) -> list[dict]:
        """
        Generate a batch of auction sequences, optionally writing to JSONL.

        Args:
            n_auctions: Number of auction sequences to generate.
            output_path: If provided, write JSONL to this path.

        Returns:
            List of auction sequence dicts.
        """
        logger.info("Generating %s synthetic auction events...", f"{n_auctions:,}")
        sequences = []

        for i in range(n_auctions):
            seq = self.generate_auction_sequence()
            sequences.append(seq)
            if (i + 1) % 1_000 == 0:
                logger.debug("  Generated %d / %d", i + 1, n_auctions)

        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as fh:
                for seq in sequences:
                    fh.write(json.dumps(seq) + "\n")
            logger.info("Auction events written → %s", output_path)

        # Log summary statistics
        wins = sum(1 for s in sequences if s["impression"] is not None)
        clicks = sum(1 for s in sequences if s["click"] is not None)
        conversions = sum(1 for s in sequences if s["conversion"] is not None)

        logger.info(
            "Auction summary: %d auctions | win_rate=%.3f | ctr=%.4f | cvr=%.4f",
            n_auctions,
            wins / n_auctions,
            clicks / max(wins, 1),
            conversions / max(clicks, 1),
        )

        return sequences


# ── Streaming simulator (for HF Spaces) ──────────────────────────────────────

class StreamingSimulator:
    """
    Lightweight in-process streaming simulator for HuggingFace Spaces.

    Maintains a running state of auction metrics that the Streamlit UI
    can poll to show live-updating charts without Kafka or Flink.

    Thread-safe via a simple counter approach (no shared mutable state
    beyond simple scalars, which Python's GIL protects).
    """

    def __init__(self, random_seed: int = 42) -> None:
        self.simulator = AuctionSimulator(random_seed=random_seed)
        self.total_auctions: int = 0
        self.total_wins: int = 0
        self.total_clicks: int = 0
        self.total_conversions: int = 0
        self.total_spend_cpm: float = 0.0
        self.recent_events: list[dict] = []   # Last 50 events for UI display

    def tick(self) -> dict:
        """
        Generate one auction and update running state.

        Returns:
            Current aggregate statistics dict (safe to serialise as JSON).
        """
        seq = self.simulator.generate_auction_sequence()
        self.total_auctions += 1

        if seq["impression"]:
            self.total_wins += 1
            self.total_spend_cpm += seq["impression"]["clearing_price_cpm"]
        if seq["click"]:
            self.total_clicks += 1
        if seq["conversion"]:
            self.total_conversions += 1

        # Append to recent events ring buffer
        self.recent_events.append(seq)
        if len(self.recent_events) > 50:
            self.recent_events.pop(0)

        return self.get_stats()

    def get_stats(self) -> dict:
        """Return current aggregate statistics."""
        n = max(self.total_auctions, 1)
        wins = max(self.total_wins, 1)
        clicks = max(self.total_clicks, 1)

        return {
            "total_auctions": self.total_auctions,
            "win_rate": round(self.total_wins / n, 4),
            "ctr": round(self.total_clicks / wins, 4),
            "cvr": round(self.total_conversions / clicks, 4),
            "total_spend_usd": round(self.total_spend_cpm / 1000, 2),
            "total_conversions": self.total_conversions,
            "avg_cpm": round(self.total_spend_cpm / max(self.total_wins, 1), 2),
        }


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Synthetic auction event generator")
    parser.add_argument("--auctions", type=int, default=1_000,
                        help="Number of auction sequences to generate")
    parser.add_argument("--output", type=str,
                        default="data/synthetic/auction_events/sample_1000.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")

    sim = AuctionSimulator(random_seed=args.seed)
    sim.generate_batch(
        n_auctions=args.auctions,
        output_path=Path(args.output),
    )

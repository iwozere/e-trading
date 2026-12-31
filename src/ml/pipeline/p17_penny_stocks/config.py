"""
P17 Penny Stock Screener — Pipeline Configuration
"""

from dataclasses import dataclass, field

from src.ml.pipeline.shared.config import FundamentalFilterConfig, UniverseConfig


@dataclass
class P17FilterConfig(FundamentalFilterConfig):
    """Hard filter thresholds applied at the universe screening stage."""

    # Price range — defines the penny stock universe
    min_price: float = 0.50
    max_price: float = 10.00

    # Liquidity
    min_daily_volume: int = 500_000
    min_avg_dollar_volume: float = 1_000_000.0
    min_avg_volume: int = 500_000  # satisfies FundamentalFilterConfig.min_avg_volume

    # Market cap
    min_market_cap: int = 30_000_000  # $30M
    max_market_cap: int = 2_000_000_000  # $2B

    # Float (public shares)
    min_float: int = 5_000_000  # 5M shares
    max_float: int = 50_000_000  # 50M shares

    # Financial survival hard-stops
    min_cash_runway_months: float = 6.0
    max_debt_to_cash: float = 5.0

    # Risk controls
    max_intraday_spread_pct: float = 0.08  # 8% bid-ask spread
    max_offerings_last_12m: int = 3

    # Data download parameters
    ohlcv_lookback_days: int = 90
    ohlcv_chunk_size: int = 50
    # After about 1,000 tickers Yahoo refuses requests for about 2 minutes, answers about 250 more, and so on
    yahoo_pause_s: float = 60.0
    # The universe download stops here, so that the other stages fit into the job's 7,200 s
    universe_time_limit_s: float = 5_400.0


@dataclass
class P17TechnicalConfig:
    """Technical analysis indicator parameters."""

    # Relative volume
    rvol_lookback_days: int = 30
    rvol_strong_threshold: float = 3.0

    # Price momentum
    momentum_20d_max: float = 3.00  # >300% 20d return → late euphoric spike, penalise

    # Bollinger Band squeeze detection
    bb_period: int = 20
    bb_std: float = 2.0
    bb_squeeze_width_pct: float = 0.10  # BB width < 10% of mid → squeeze

    # ATR
    atr_period: int = 14

    # Breakout lookback windows
    breakout_lookback_20d: int = 20
    breakout_lookback_50d: int = 50

    # Accumulation: count of high-volume green days
    accumulation_lookback_days: int = 20

    # Pre-breakout coil: high–low range over this many sessions (incl. today)
    setup_range_days: int = 10


@dataclass
class P17ShortSqueezeConfig:
    """Short squeeze detection thresholds."""

    si_moderate_threshold: float = 0.10  # 10% of float
    si_high_threshold: float = 0.20  # 20% of float
    si_extreme_threshold: float = 0.30  # 30% of float — adds halt risk flag

    days_to_cover_threshold: float = 3.0
    min_rvol_for_trigger: float = 2.5  # squeeze only scores high when volume confirms

    # Extra liquidity requirement when SI is extreme
    high_si_min_volume: int = 1_000_000


@dataclass
class P17ScoringConfig:
    """Composite score weights and tier assignment thresholds."""

    # Weights — must sum to 1.0
    weight_momentum: float = 0.25
    weight_volume: float = 0.20
    weight_technical: float = 0.15
    weight_fundamentals: float = 0.15
    weight_catalyst: float = 0.10  # live since the CatalystAgent (8-K detection) landed
    weight_short_squeeze: float = 0.10
    weight_accumulation: float = 0.05

    # Dilution hard penalties — deducted from weighted sum after scoring
    penalty_atm_offering: float = 20.0
    penalty_convertible_debt: float = 30.0
    penalty_reverse_split: float = 40.0
    penalty_shelf_offering: float = 15.0
    penalty_warrant_issuance: float = 10.0

    # Tier thresholds (applied to final_score after dilution deductions)
    tier_a_min_score: float = 75.0
    tier_b_min_score: float = 55.0
    tier_c_min_score: float = 35.0

    # Mandatory conditions to mark as EXPLOSIVE_CANDIDATE
    mandatory_rvol: float = 3.0
    mandatory_dilution_penalty_max: float = 30.0

    # Minimum score to trigger alert notification
    min_alert_score: float = 75.0

    # Extension gate — a candidate whose move already happened is demoted out of
    # Tier A/B and can never be EXPLOSIVE. Prod history (May–Nov 2026): A/B signals fired
    # at a median +43% 5d run-up and lost a median 9% over the next 10 sessions.
    max_alert_5d_return: float = 0.30
    max_alert_extension_atr: float = 3.0  # close more than 3 ATR above SMA20

    # Pre-breakout setup ("coiled, not yet moved") watchlist gates
    setup_max_5d_return: float = 0.15
    setup_min_20d_return: float = -0.15
    setup_max_20d_return: float = 0.30
    setup_max_below_50d_high: float = 0.15  # close within 15% below the prior 50-session high
    setup_max_rvol: float = 4.0  # above this the stock is already moving
    setup_min_score: float = 60.0

    # Setup sub-score weights — must sum to 1.0
    setup_weight_coil: float = 0.30
    setup_weight_proximity: float = 0.25
    setup_weight_volume: float = 0.20
    setup_weight_accumulation: float = 0.15
    setup_weight_short_squeeze: float = 0.10

    def __post_init__(self) -> None:
        total = (
            self.weight_momentum
            + self.weight_volume
            + self.weight_technical
            + self.weight_fundamentals
            + self.weight_catalyst
            + self.weight_short_squeeze
            + self.weight_accumulation
        )
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"P17ScoringConfig sub-score weights must sum to 1.0, got {total}")
        setup_total = (
            self.setup_weight_coil
            + self.setup_weight_proximity
            + self.setup_weight_volume
            + self.setup_weight_accumulation
            + self.setup_weight_short_squeeze
        )
        if abs(setup_total - 1.0) > 1e-6:
            raise ValueError(f"P17ScoringConfig setup weights must sum to 1.0, got {setup_total}")


@dataclass
class P17CatalystConfig:
    """Bullish catalyst detection thresholds (SEC 8-K material events)."""

    # Catalysts decay fast — only filings within this window are considered, and
    # more recent ones are weighted more heavily inside the agent.
    lookback_days: int = 30

    # Pre-recency base points (0–100) by catalyst strength.
    # Tier 1: FDA/clearance, M&A, material definitive agreement (contract/partnership),
    #         guidance raise, defense/nuclear/rare-earth award.
    # Tier 2: generic press release / Reg-FD disclosure, earnings event, thematic mention.
    points_tier1: float = 90.0
    points_tier2: float = 55.0

    # Added (capped at 100) when two or more distinct catalyst categories fire.
    multi_catalyst_bonus: float = 10.0


@dataclass
class P17FilingsConfig:
    """Insider (Form 4), ownership (13D/G) and scheduled-catalyst (P20 Kestrel) annotation."""

    # Filings counted when filed in (target_date − lookback_days, target_date], calendar days.
    # Event study 2026-11-07 (CR-2026-11-06 §8): an initial 13G filed in the last 5 days
    # → fwd10 mean +6.8% vs −2.0% baseline (107 episodes); 30-day windows had no edge.
    lookback_days: int = 5
    cluster_min_insiders: int = 2  # "insider_cluster" signal

    # Scheduled catalysts from k20_catalysts: events within this many days of the run day.
    kestrel_enabled: bool = True
    kestrel_days_ahead: int = 30
    # Kestrel's table is a current snapshot — skip it for back-dated runs older than this.
    kestrel_max_target_age_days: int = 4

    # Email "watch" section for fresh-13G names that are not Tier A/B.
    watch_13g_enabled: bool = True
    watch_max_names: int = 10


@dataclass
class P17AlertConfig:
    """Alert and notification settings."""

    enabled: bool = True
    min_alert_score: float = 75.0
    telegram_enabled: bool = True
    email_enabled: bool = True  # Tier A/B picks emailed at end of each daily run (requires user_id)


@dataclass
class P17PipelineConfig:
    """Complete P17 pipeline configuration."""

    filter_config: P17FilterConfig
    universe_config: UniverseConfig
    technical_config: P17TechnicalConfig
    short_squeeze_config: P17ShortSqueezeConfig
    scoring_config: P17ScoringConfig
    catalyst_config: P17CatalystConfig
    alert_config: P17AlertConfig
    filings_config: P17FilingsConfig = field(default_factory=P17FilingsConfig)

    save_intermediate_results: bool = True
    verbose_logging: bool = True
    user_id: str | None = None

    @classmethod
    def create_default(cls) -> "P17PipelineConfig":
        """Create a pipeline config with sensible production defaults."""
        universe_cfg = UniverseConfig()
        universe_cfg.cache_ttl_hours = 24
        universe_cfg.exclude_etfs = True
        universe_cfg.exclude_test_issues = True

        return cls(
            filter_config=P17FilterConfig(),
            universe_config=universe_cfg,
            technical_config=P17TechnicalConfig(),
            short_squeeze_config=P17ShortSqueezeConfig(),
            scoring_config=P17ScoringConfig(),
            catalyst_config=P17CatalystConfig(),
            alert_config=P17AlertConfig(),
        )

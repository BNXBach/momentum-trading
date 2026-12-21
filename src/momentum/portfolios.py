import numpy as np
import pandas as pd


def long_short_quantile_weights(
    signal: pd.Series,
    top_quantile: float = 0.8,
    bottom_quantile: float = 0.2,
    gross_exposure: float = 1.0,
) -> pd.Series:
    """
    Equal-weighted long-short portfolio.

    Total gross exposure is controlled by gross_exposure.

    If gross_exposure = 1:
        Long leg sums to +0.5
        Short leg sums to -0.5

    If gross_exposure = 2:
        Long leg sums to +1.0
        Short leg sums to -1.0
    """
    signal = signal.dropna()
    weights = pd.Series(0.0, index=signal.index)

    if signal.empty:
        return weights

    top_cutoff = signal.quantile(top_quantile)
    bottom_cutoff = signal.quantile(bottom_quantile)

    longs = signal[signal >= top_cutoff].index
    shorts = signal[signal <= bottom_cutoff].index

    long_budget = gross_exposure / 2.0
    short_budget = gross_exposure / 2.0

    if len(longs) > 0:
        weights.loc[longs] = long_budget / len(longs)

    if len(shorts) > 0:
        weights.loc[shorts] = -short_budget / len(shorts)

    return weights


def time_series_weights(
    signal: pd.Series,
    gross_exposure: float = 1.0,
) -> pd.Series:
    """
    Time-series momentum weights.

    Long assets with positive signal.
    Short assets with negative signal.

    Gross exposure is controlled.
    """
    signal = signal.dropna()
    weights = pd.Series(0.0, index=signal.index)

    longs = signal[signal > 0].index
    shorts = signal[signal < 0].index

    long_budget = gross_exposure / 2.0
    short_budget = gross_exposure / 2.0

    if len(longs) > 0 and len(shorts) > 0:
        weights.loc[longs] = long_budget / len(longs)
        weights.loc[shorts] = -short_budget / len(shorts)

    elif len(longs) > 0:
        weights.loc[longs] = gross_exposure / len(longs)

    elif len(shorts) > 0:
        weights.loc[shorts] = -gross_exposure / len(shorts)

    return weights


def equal_weight_weights(asset_ids: pd.Index) -> pd.Series:
    """
    Equal-weight long-only portfolio.
    """
    if len(asset_ids) == 0:
        return pd.Series(dtype=float)

    return pd.Series(1.0 / len(asset_ids), index=asset_ids)


def compute_turnover(
    current_weights: pd.Series,
    previous_weights: pd.Series | None,
) -> float:
    """
    Monthly turnover = sum absolute changes in weights.

    If previous_weights is None, assume first portfolio is opened from cash.
    """
    if previous_weights is None:
        return current_weights.abs().sum()

    all_assets = current_weights.index.union(previous_weights.index)

    current = current_weights.reindex(all_assets).fillna(0.0)
    previous = previous_weights.reindex(all_assets).fillna(0.0)

    return (current - previous).abs().sum()


def cumulative_return(window_returns: pd.DataFrame) -> pd.Series:
    """
    Compute cumulative simple return for each asset over a window.
    Requires complete data in the window.
    """
    return (1.0 + window_returns).prod(skipna=False) - 1.0


def trend_salience_weights(
    window_returns: pd.DataFrame,
    top_quantile: float = 0.8,
    bottom_quantile: float = 0.2,
    gross_exposure: float = 1.0,
) -> pd.Series:
    """
    Trend Salience Momentum.

    Logic:
    1. Use full 12-month return to identify conventional winners and losers.
    2. Among winners, select salient winners: recent trend is strengthening.
    3. Among losers, select salient losers: recent trend is worsening.
    4. Long salient winners, short salient losers.

    With gross_exposure = 1:
        long leg = +0.5
        short leg = -0.5
    """
    assets = window_returns.columns
    weights = pd.Series(0.0, index=assets)

    if window_returns.shape[0] < 12:
        return weights

    full_12m = cumulative_return(window_returns)
    previous_6m = cumulative_return(window_returns.iloc[:6])
    recent_6m = cumulative_return(window_returns.iloc[6:])

    # Trend strength / acceleration.
    # Positive means recent trend improved versus previous 6 months.
    trend_strength = recent_6m - previous_6m

    full_12m = full_12m.dropna()
    trend_strength = trend_strength.reindex(full_12m.index).dropna()

    if full_12m.empty or trend_strength.empty:
        return weights

    winner_cutoff = full_12m.quantile(top_quantile)
    loser_cutoff = full_12m.quantile(bottom_quantile)

    winners = full_12m[full_12m >= winner_cutoff].index
    losers = full_12m[full_12m <= loser_cutoff].index

    winner_trend_strength = trend_strength.reindex(winners).dropna()
    loser_trend_strength = trend_strength.reindex(losers).dropna()

    if winner_trend_strength.empty or loser_trend_strength.empty:
        return weights

    # Salient winners = winners with stronger-than-median trend acceleration.
    salient_winners = winner_trend_strength[
        winner_trend_strength >= winner_trend_strength.median()
    ].index

    # Salient losers = losers with weaker-than-median trend acceleration.
    # In other words, their recent trend is getting worse.
    salient_losers = loser_trend_strength[
        loser_trend_strength <= loser_trend_strength.median()
    ].index

    long_budget = gross_exposure / 2.0
    short_budget = gross_exposure / 2.0

    if len(salient_winners) > 0:
        weights.loc[salient_winners] = long_budget / len(salient_winners)

    if len(salient_losers) > 0:
        weights.loc[salient_losers] = -short_budget / len(salient_losers)

    return weights


def fresh_momentum_weights(
    window_returns: pd.DataFrame,
    top_quantile: float = 0.8,
    bottom_quantile: float = 0.2,
    gross_exposure: float = 1.0,
    fallback_to_rank: bool = True,
    min_leg_size: int = 10,
) -> pd.Series:
    """
    Simplified Fresh Momentum using a 12-month formation window.

    Logic:
    - Split the formation window into:
        previous 6 months and recent 6 months.

    Fresh winner:
        recent 6-month winner, but previous 6-month loser/weak performer.

    Fresh loser:
        recent 6-month loser, but previous 6-month winner/strong performer.

    This captures newly emerging momentum rather than stale momentum.
    """
    assets = window_returns.columns
    weights = pd.Series(0.0, index=assets)

    if window_returns.shape[0] < 12:
        return weights

    previous_6m = cumulative_return(window_returns.iloc[:6])
    recent_6m = cumulative_return(window_returns.iloc[6:])

    signal_data = pd.DataFrame(
        {
            "previous_6m": previous_6m,
            "recent_6m": recent_6m,
        }
    ).dropna()

    if signal_data.empty:
        return weights

    recent_winner_cutoff = signal_data["recent_6m"].quantile(top_quantile)
    recent_loser_cutoff = signal_data["recent_6m"].quantile(bottom_quantile)

    previous_winner_cutoff = signal_data["previous_6m"].quantile(top_quantile)
    previous_loser_cutoff = signal_data["previous_6m"].quantile(bottom_quantile)

    fresh_winners = signal_data[
        (signal_data["recent_6m"] >= recent_winner_cutoff)
        & (signal_data["previous_6m"] <= previous_loser_cutoff)
    ].index

    fresh_losers = signal_data[
        (signal_data["recent_6m"] <= recent_loser_cutoff)
        & (signal_data["previous_6m"] >= previous_winner_cutoff)
    ].index

    # Sometimes strict fresh winner/fresh loser conditions may produce very few assets.
    # In that case, fallback to a smoother score:
    # recent momentum minus previous momentum.
    if fallback_to_rank and (
    len(fresh_winners) < min_leg_size or len(fresh_losers) < min_leg_size):
        fresh_score = signal_data["recent_6m"] - signal_data["previous_6m"]

        top_cutoff = fresh_score.quantile(top_quantile)
        bottom_cutoff = fresh_score.quantile(bottom_quantile)

        fresh_winners = fresh_score[fresh_score >= top_cutoff].index
        fresh_losers = fresh_score[fresh_score <= bottom_cutoff].index

    long_budget = gross_exposure / 2.0
    short_budget = gross_exposure / 2.0

    if len(fresh_winners) > 0:
        weights.loc[fresh_winners] = long_budget / len(fresh_winners)

    if len(fresh_losers) > 0:
        weights.loc[fresh_losers] = -short_budget / len(fresh_losers)

    return weights



def long_only_quantile_weights(
    signal: pd.Series,
    top_quantile: float = 0.8,
    gross_exposure: float = 1.0,
) -> pd.Series:
    """
    Equal-weighted long-only portfolio.

    Long assets above top_quantile.
    Weights sum to gross_exposure.
    """
    signal = signal.dropna()
    weights = pd.Series(0.0, index=signal.index)

    if signal.empty:
        return weights

    cutoff = signal.quantile(top_quantile)
    longs = signal[signal >= cutoff].index

    if len(longs) > 0:
        weights.loc[longs] = gross_exposure / len(longs)

    return weights


def random_long_short_weights(
    asset_ids: pd.Index,
    top_fraction: float = 0.2,
    bottom_fraction: float = 0.2,
    gross_exposure: float = 1.0,
    rng=None,
) -> pd.Series:
    """
    Random market-neutral long-short benchmark.

    Randomly long top_fraction of assets and short bottom_fraction of assets.
    This is not based on information, so it is a fairer benchmark for long-short strategies.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    asset_ids = pd.Index(asset_ids)
    weights = pd.Series(0.0, index=asset_ids)

    n_assets = len(asset_ids)

    if n_assets == 0:
        return weights

    n_longs = max(1, int(n_assets * top_fraction))
    n_shorts = max(1, int(n_assets * bottom_fraction))

    shuffled = rng.permutation(asset_ids)

    longs = shuffled[:n_longs]
    shorts = shuffled[n_longs : n_longs + n_shorts]

    long_budget = gross_exposure / 2.0
    short_budget = gross_exposure / 2.0

    weights.loc[longs] = long_budget / len(longs)
    weights.loc[shorts] = -short_budget / len(shorts)

    return weights



def split_long_short_legs(weights: pd.Series) -> tuple[pd.Series, pd.Series]:
    """
    Split a portfolio into normalized long and short leg weights.

    Returns:
        long_weights: positive weights normalized to sum to 1
        short_weights: absolute short weights normalized to sum to 1

    These are used to compute pure long-leg and short-leg returns.
    """
    long_weights = weights[weights > 0].copy()
    short_weights = -weights[weights < 0].copy()

    if long_weights.sum() > 0:
        long_weights = long_weights / long_weights.sum()

    if short_weights.sum() > 0:
        short_weights = short_weights / short_weights.sum()

    return long_weights, short_weights


def trend_salience_long_only_weights(
    window_returns: pd.DataFrame,
    top_quantile: float = 0.8,
    gross_exposure: float = 1.0,
) -> pd.Series:
    """
    Long-only Trend Salience Momentum.

    Long conventional winners whose recent trend is strengthening.
    """
    assets = window_returns.columns
    weights = pd.Series(0.0, index=assets)

    if window_returns.shape[0] < 12:
        return weights

    full_12m = cumulative_return(window_returns)
    previous_6m = cumulative_return(window_returns.iloc[:6])
    recent_6m = cumulative_return(window_returns.iloc[6:])

    trend_strength = recent_6m - previous_6m

    signal_data = pd.DataFrame(
        {
            "full_12m": full_12m,
            "trend_strength": trend_strength,
        }
    ).dropna()

    if signal_data.empty:
        return weights

    winner_cutoff = signal_data["full_12m"].quantile(top_quantile)
    winners = signal_data[signal_data["full_12m"] >= winner_cutoff]

    if winners.empty:
        return weights

    salient_cutoff = winners["trend_strength"].median()
    salient_winners = winners[winners["trend_strength"] >= salient_cutoff].index

    if len(salient_winners) > 0:
        weights.loc[salient_winners] = gross_exposure / len(salient_winners)

    return weights

def fresh_momentum_long_only_weights(
    window_returns: pd.DataFrame,
    top_quantile: float = 0.8,
    bottom_quantile: float = 0.2,
    gross_exposure: float = 1.0,
    fallback_to_rank: bool = True,
    min_leg_size: int = 10,
) -> pd.Series:
    """
    Long-only Fresh Momentum.

    Long assets that are recent 6-month winners but were weak in the previous 6 months.
    """
    assets = window_returns.columns
    weights = pd.Series(0.0, index=assets)

    if window_returns.shape[0] < 12:
        return weights

    previous_6m = cumulative_return(window_returns.iloc[:6])
    recent_6m = cumulative_return(window_returns.iloc[6:])

    signal_data = pd.DataFrame(
        {
            "previous_6m": previous_6m,
            "recent_6m": recent_6m,
        }
    ).dropna()

    if signal_data.empty:
        return weights

    recent_winner_cutoff = signal_data["recent_6m"].quantile(top_quantile)
    previous_loser_cutoff = signal_data["previous_6m"].quantile(bottom_quantile)

    fresh_winners = signal_data[
        (signal_data["recent_6m"] >= recent_winner_cutoff)
        & (signal_data["previous_6m"] <= previous_loser_cutoff)
    ].index

    if fallback_to_rank and len(fresh_winners) < min_leg_size:
        fresh_score = signal_data["recent_6m"] - signal_data["previous_6m"]
        cutoff = fresh_score.quantile(top_quantile)
        fresh_winners = fresh_score[fresh_score >= cutoff].index

    if len(fresh_winners) > 0:
        weights.loc[fresh_winners] = gross_exposure / len(fresh_winners)

    return weights

def positive_signal_long_only_weights(
    signal: pd.Series,
    gross_exposure: float = 1.0,
) -> pd.Series:
    """
    Long-only time-series momentum.

    Long every asset with a positive own past return.
    Weights sum to gross_exposure.
    """
    signal = signal.dropna()
    weights = pd.Series(0.0, index=signal.index)

    longs = signal[signal > 0].index

    if len(longs) > 0:
        weights.loc[longs] = gross_exposure / len(longs)

    return weights


def rank_weighted_long_only_weights(
    signal: pd.Series,
    top_quantile: float = 0.8,
    gross_exposure: float = 1.0,
    rank_blend: float = 1.0,
) -> pd.Series:
    """Long-only portfolio with larger weights for stronger winners."""
    if not 0.0 <= rank_blend <= 1.0:
        raise ValueError("rank_blend must be between 0 and 1")
    signal = signal.dropna()
    weights = pd.Series(0.0, index=signal.index)

    if signal.empty:
        return weights

    winners = signal[signal >= signal.quantile(top_quantile)]

    ranks = winners.rank(method="first", ascending=True)

    rank_weights = ranks / ranks.sum()
    blended_weights = (
        rank_blend * rank_weights
        + (1.0 - rank_blend) / len(winners)
    )

    weights.loc[winners.index] = gross_exposure * blended_weights

    return weights


def rank_weighted_long_short_weights(
    signal: pd.Series,
    top_quantile: float = 0.8,
    bottom_quantile: float = 0.2,
    gross_exposure: float = 1.0,
    rank_blend: float = 1.0,
) -> pd.Series:
    """
    Rank-weighted long-short portfolio.

    Same bucket selection as conventional momentum:
        - long top quantile
        - short bottom quantile

    Difference:
        - stronger winners receive larger long weights
        - worse losers receive larger short weights

    With gross_exposure = 1:
        long leg sums to +0.5
        short leg sums to -0.5
    """
    if not 0.0 <= rank_blend <= 1.0:
        raise ValueError("rank_blend must be between 0 and 1")
    signal = signal.dropna()
    weights = pd.Series(0.0, index=signal.index)

    if signal.empty:
        return weights

    top_cutoff = signal.quantile(top_quantile)
    bottom_cutoff = signal.quantile(bottom_quantile)

    longs = signal[signal >= top_cutoff]
    shorts = signal[signal <= bottom_cutoff]

    long_budget = gross_exposure / 2.0
    short_budget = gross_exposure / 2.0

    if len(longs) > 0:
        # Higher signal = stronger winner = larger weight
        long_scores = longs.rank(method="first", ascending=True)
        long_scores = long_scores / long_scores.sum()
        long_scores = (
            rank_blend * long_scores
            + (1.0 - rank_blend) / len(longs)
        )
        weights.loc[longs.index] = long_budget * long_scores

    if len(shorts) > 0:
        # Lower signal = worse loser = larger short weight
        short_scores = shorts.rank(method="first", ascending=False)
        short_scores = short_scores / short_scores.sum()
        short_scores = (
            rank_blend * short_scores
            + (1.0 - rank_blend) / len(shorts)
        )
        weights.loc[shorts.index] = -short_budget * short_scores

    return weights


def value_weighted_long_short_weights(
    signal: pd.Series,
    size: pd.Series,
    top_quantile: float = 0.8,
    bottom_quantile: float = 0.2,
    gross_exposure: float = 1.0,
) -> pd.Series:
    """
    Value-weighted long-short portfolio.

    Same bucket selection as conventional momentum:
        - long top quantile
        - short bottom quantile

    Difference:
        - weights inside each leg are proportional to market cap

    With gross_exposure = 1:
        long leg sums to +0.5
        short leg sums to -0.5
    """
    signal = signal.dropna()
    size = size.reindex(signal.index)

    weights = pd.Series(0.0, index=signal.index)

    if signal.empty:
        return weights

    top_cutoff = signal.quantile(top_quantile)
    bottom_cutoff = signal.quantile(bottom_quantile)

    longs = signal[signal >= top_cutoff].index
    shorts = signal[signal <= bottom_cutoff].index

    long_size = size.reindex(longs)
    short_size = size.reindex(shorts)

    long_size = long_size[(long_size > 0) & long_size.notna()]
    short_size = short_size[(short_size > 0) & short_size.notna()]

    long_budget = gross_exposure / 2.0
    short_budget = gross_exposure / 2.0

    if len(long_size) > 0:
        weights.loc[long_size.index] = long_budget * long_size / long_size.sum()

    if len(short_size) > 0:
        weights.loc[short_size.index] = -short_budget * short_size / short_size.sum()

    return weights

def inverse_volatility_weighted_long_short_weights(
    signal: pd.Series,
    volatility: pd.Series,
    top_quantile: float = 0.8,
    bottom_quantile: float = 0.2,
    gross_exposure: float = 1.0,
    min_volatility: float = 1e-6,
) -> pd.Series:
    """
    Inverse-volatility-weighted long-short portfolio.

    Same bucket selection as conventional momentum:
        - long top quantile
        - short bottom quantile

    Difference:
        - weights inside each leg are proportional to 1 / past volatility

    With gross_exposure = 1:
        long leg sums to +0.5
        short leg sums to -0.5
    """
    signal = signal.dropna()
    volatility = volatility.reindex(signal.index)

    weights = pd.Series(0.0, index=signal.index)

    if signal.empty:
        return weights

    top_cutoff = signal.quantile(top_quantile)
    bottom_cutoff = signal.quantile(bottom_quantile)

    longs = signal[signal >= top_cutoff].index
    shorts = signal[signal <= bottom_cutoff].index

    long_vol = volatility.reindex(longs)
    short_vol = volatility.reindex(shorts)

    long_vol = long_vol[(long_vol > min_volatility) & long_vol.notna()]
    short_vol = short_vol[(short_vol > min_volatility) & short_vol.notna()]

    long_budget = gross_exposure / 2.0
    short_budget = gross_exposure / 2.0

    if len(long_vol) > 0:
        long_scores = 1.0 / long_vol
        weights.loc[long_scores.index] = long_budget * long_scores / long_scores.sum()

    if len(short_vol) > 0:
        short_scores = 1.0 / short_vol
        weights.loc[short_scores.index] = -short_budget * short_scores / short_scores.sum()

    return weights
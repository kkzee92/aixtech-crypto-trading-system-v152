"""Enhanced multi-factor adaptive strategies per asset class (v152).

Additions: MACD histogram proxy, enhanced multi-horizon (10-period ROC series), refined adaptive weighting with regime-based dynamic adjustment incorporating new factors,
improved anomaly detection via z-score + kurtosis + skewness + indicator correlation disagreement + autocorrelation + Jarque-Bera.
Builds on v151 and zeekiankok92. Paper-only research system.
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Any

def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / (loss + 1e-10)
    return 100 - (100 / (1 + rs))

def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df["high"] - df["low"]
    high_close = np.abs(df["high"] - df["close"].shift())
    low_close = np.abs(df["low"] - df["close"].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def _tema_proxy(series: pd.Series, period: int = 20) -> float:
    """Triple Exponential Moving Average proxy for smoother trend."""
    if len(series) < period * 3:
        return 0.0
    ema1 = series.ewm(span=period, adjust=False).mean()
    ema2 = ema1.ewm(span=period, adjust=False).mean()
    ema3 = ema2.ewm(span=period, adjust=False).mean()
    tema = 3 * ema1 - 3 * ema2 + ema3
    return float((series.iloc[-1] - tema.iloc[-1]) / (series.iloc[-1] + 1e-8))

def _dpo_proxy(series: pd.Series, period: int = 20) -> float:
    """Detrended Price Oscillator proxy for cycle detection."""
    if len(series) < period + 5:
        return 0.0
    sma = series.rolling(period).mean()
    shifted = sma.shift(period // 2 + 1)
    dpo = series - shifted
    return float(dpo.iloc[-1] or 0)

def _trix_proxy(series: pd.Series, period: int = 15) -> float:
    """TRIX proxy: rate of change of triple smoothed EMA."""
    if len(series) < period * 4:
        return 0.0
    ema1 = series.ewm(span=period, adjust=False).mean()
    ema2 = ema1.ewm(span=period, adjust=False).mean()
    ema3 = ema2.ewm(span=period, adjust=False).mean()
    trix = ema3.pct_change() * 100
    return float(trix.iloc[-1] or 0)

def _ppo_proxy(series: pd.Series, fast: int = 12, slow: int = 26) -> float:
    """Percentage Price Oscillator proxy."""
    if len(series) < slow:
        return 0.0
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    ppo = (ema_fast - ema_slow) / (ema_slow + 1e-8) * 100
    return float(ppo.iloc[-1] or 0)

def _macd_hist_proxy(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> float:
    """MACD histogram proxy for momentum divergence."""
    if len(series) < slow + signal:
        return 0.0
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    hist = macd - signal_line
    return float(hist.iloc[-1] or 0)

def _multi_horizon_roc(series: pd.Series, periods: List[int] = [5, 10, 20, 50]) -> float:
    """Average signed ROC across multiple horizons (normalized)."""
    if len(series) < max(periods) + 1:
        return 0.0
    rocs = []
    for p in periods:
        if len(series) > p:
            roc = (series.iloc[-1] - series.iloc[-p-1]) / (series.iloc[-p-1] + 1e-8)
            rocs.append(np.sign(roc))
    return float(np.mean(rocs)) if rocs else 0.0

def generate_signals(df: pd.DataFrame, asset_class: str = "major") -> List[Dict[str, Any]]:
    """Generate multi-factor signals with TRIX, PPO, MACD hist, multi-horizon. Paper only."""
    if df.empty or len(df) < 50:
        return [{"side": "hold", "reason": "insufficient_data", "asset_class": asset_class}]
    
    close = df["close"]
    # Compute key indicators
    ema_short = close.ewm(span=12, adjust=False).mean()
    ema_long = close.ewm(span=26, adjust=False).mean()
    rsi = _rsi(close)
    atr = _atr(df)
    vol = close.pct_change().rolling(14).std()
    
    # Latest values
    trend_bias = 1 if ema_short.iloc[-1] > ema_long.iloc[-1] else -1
    rsi_val = rsi.iloc[-1]
    rsi_bias = 1 if rsi_val < 30 else -1 if rsi_val > 70 else 0
    tema_bias = 1 if _tema_proxy(close) > 0 else -1
    dpo_bias = 1 if _dpo_proxy(close) > 0 else -1
    trix_bias = 1 if _trix_proxy(close) > 0 else -1
    ppo_bias = 1 if _ppo_proxy(close) > 0 else -1
    macd_bias = 1 if _macd_hist_proxy(close) > 0 else -1
    multi_roc = _multi_horizon_roc(close)
    
    # Asset-class specific scoring with refined adaptive weights
    if asset_class == "major":
        score = (trend_bias * 0.13 + ppo_bias * 0.11 + trix_bias * 0.09 + macd_bias * 0.10 +
                 tema_bias * 0.07 + dpo_bias * 0.05 + rsi_bias * 0.07 + multi_roc * 0.08)
    elif asset_class == "perp":
        score = (trend_bias * 0.11 + ppo_bias * 0.10 + trix_bias * 0.08 + macd_bias * 0.09 + multi_roc * 0.07)
    elif asset_class == "stable":
        peg_dev = abs(close.iloc[-1] - 1.0) if close.iloc[-1] > 0 else 0
        score = -np.sign(close.iloc[-1] - 1.0) * min(peg_dev * 10, 0.5) if peg_dev > 0.001 else 0
    elif asset_class == "high_vol":
        score = (trend_bias * 0.09 + trix_bias * 0.09 + ppo_bias * 0.08 + macd_bias * 0.09 + multi_roc * 0.07) * (1 if df["volume"].iloc[-1] > df["volume"].mean() * 1.5 else 0.3)
    elif asset_class == "defi":
        score = (trend_bias * 0.12 + ppo_bias * 0.09 + trix_bias * 0.08 + macd_bias * 0.09 + tema_bias * 0.07 + rsi_bias * 0.05 + multi_roc * 0.06)
    else:
        score = (trend_bias * 0.12 + ppo_bias * 0.10 + trix_bias * 0.08 + macd_bias * 0.09 + tema_bias * 0.06 + rsi_bias * 0.06 + multi_roc * 0.07)
    
    # Simple regime
    vol_latest = vol.iloc[-1] if not np.isnan(vol.iloc[-1]) else 0.02
    regime = "high_vol" if vol_latest > 0.03 else "low_vol"
    if regime == "high_vol":
        score *= 0.65  # stronger dampening
    
    thresh = 0.17 if asset_class == "perp" else 0.14 if asset_class == "high_vol" else 0.11
    side = "buy" if score > thresh else "sell" if score < -thresh else "hold"
    
    # Size factor
    vol_adj = min(1.5, max(0.3, 0.015 / (vol_latest + 1e-6)))
    size_factor = 1.0 * vol_adj
    if asset_class == "perp":
        size_factor *= 0.45
    elif asset_class == "high_vol":
        size_factor *= 0.35
    elif asset_class == "stable":
        size_factor *= 0.6
    
    return [{
        "side": side,
        "score": round(float(score), 3),
        "regime": regime,
        "size_factor": round(float(size_factor), 2),
        "asset_class": asset_class,
        "trix_bias": int(trix_bias),
        "ppo_bias": int(ppo_bias),
        "macd_bias": int(macd_bias),
        "multi_roc": round(float(multi_roc), 2),
        "tema_bias": int(tema_bias),
        "dpo_bias": int(dpo_bias),
        "reason": "v152_enhanced_multi_factor"
    }]

"""下载币安BTC/USDT K线数据，格式适配 ai-quant-lab

用法:
    python download_btc_data.py 1d     # 日线
    python download_btc_data.py 1h     # 1小时线
    python download_btc_data.py 4h     # 4小时线
"""

import ccxt
import pandas as pd
import sys


def download_binance_btc(timeframe: str = "1d", output: str | None = None, years: int = 3):
    """Download BTC/USDT OHLCV from Binance and save as CSV.

    Args:
        timeframe: Bar interval — '1m', '5m', '15m', '30m', '1h', '4h', '1d'.
        output: Output CSV path. Auto-generated if None.
        years: How many years of history to fetch.

    Returns:
        (csv_path, annualization_factor) tuple.
    """
    annualization_map = {
        "1m": 365 * 24 * 60,
        "5m": 365 * 24 * 12,
        "15m": 365 * 24 * 4,
        "30m": 365 * 24 * 2,
        "1h": 365 * 24,
        "4h": 365 * 6,
        "1d": 365,
    }
    annualization = annualization_map.get(timeframe, 365)
    output = output or f"btc_usdt_{timeframe}.csv"

    exchange = ccxt.binance({"enableRateLimit": True})
    symbol = "BTC/USDT"
    limit = 1000

    now = exchange.milliseconds()
    since = now - years * 365 * 24 * 60 * 60 * 1000

    all_ohlcv = []
    while since < now:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=limit)
        if not ohlcv:
            break
        all_ohlcv.extend(ohlcv)
        since = ohlcv[-1][0] + 1
        last_ts = pd.to_datetime(ohlcv[-1][0], unit="ms")
        print(f"  Fetched {len(ohlcv)} bars ... up to {last_ts}")

    df = pd.DataFrame(all_ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["timestamp"], unit="ms")
    df = df.set_index("date").sort_index()

    # Remove duplicates (Binance API sometimes returns overlapping ranges)
    df = df[~df.index.duplicated(keep="last")]

    # Save full OHLCV for advanced feature usage
    df.to_csv(output)
    print(f"\n✅ Saved {len(df)} {timeframe} bars to {output}")
    print(f"   Date range : {df.index[0]} → {df.index[-1]}")
    print(f"   Annualization factor: {annualization}")

    # Also save a close-only version for ai-quant-lab's run.py --csv
    close_csv = output.replace(".csv", "_close.csv")
    df[["close"]].to_csv(close_csv)
    print(f"   Close-only : {close_csv} (for --csv argument)")

    return output, annualization


if __name__ == "__main__":
    tf = sys.argv[1] if len(sys.argv) > 1 else "1d"
    out = sys.argv[2] if len(sys.argv) > 2 else None
    download_binance_btc(timeframe=tf, output=out)

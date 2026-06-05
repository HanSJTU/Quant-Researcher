"""下载币安BTC/USDT 10年1小时K线数据"""
import ccxt
import pandas as pd
import time
import os

OUTPUT_DIR = os.path.expanduser("~/projects/market_data")
FULL_PATH = os.path.join(OUTPUT_DIR, "btc_usdt_1h_full.csv")
CLOSE_PATH = os.path.join(OUTPUT_DIR, "btc_usdt_1h_close.csv")

exchange = ccxt.binance({"enableRateLimit": True})
symbol = "BTC/USDT"
timeframe = "1h"
limit = 1000
years = 10

now = exchange.milliseconds()
since = now - years * 365 * 24 * 60 * 60 * 1000
print(f"Downloading {years} years of BTC/USDT {timeframe} data...")
print(f"  Since: {pd.to_datetime(since, unit='ms')}")
print(f"  Until: {pd.to_datetime(now, unit='ms')}")

all_ohlcv = []
fetch_count = 0
while since < now:
    try:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=limit)
    except Exception as e:
        print(f"  Error at {pd.to_datetime(since, unit='ms')}: {e}, retrying in 5s...")
        time.sleep(5)
        continue

    if not ohlcv:
        print("  No more data, stopping.")
        break

    all_ohlcv.extend(ohlcv)
    fetch_count += 1
    since = ohlcv[-1][0] + 1
    last_ts = pd.to_datetime(ohlcv[-1][0], unit="ms")
    first_ts = pd.to_datetime(ohlcv[0][0], unit="ms")
    print(f"  [{fetch_count}] Fetched {len(ohlcv)} bars | {first_ts} → {last_ts} | total: {len(all_ohlcv)}")

    # Rate limit courtesy
    time.sleep(0.1)

print(f"\nTotal bars fetched: {len(all_ohlcv)}")

# Build DataFrame
df = pd.DataFrame(all_ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
df["date"] = pd.to_datetime(df["timestamp"], unit="ms")
df = df.set_index("date").sort_index()
df = df[~df.index.duplicated(keep="last")]

# Save full OHLCV
df.to_csv(FULL_PATH)
print(f"\n✅ Full OHLCV saved: {FULL_PATH}")
print(f"   Rows: {len(df)}")
print(f"   Date range: {df.index[0]} → {df.index[-1]}")
file_size_mb = os.path.getsize(FULL_PATH) / (1024 * 1024)
print(f"   File size: {file_size_mb:.2f} MB")

# Save close-only
df[["close"]].to_csv(CLOSE_PATH)
close_size_mb = os.path.getsize(CLOSE_PATH) / (1024 * 1024)
print(f"✅ Close-only saved: {CLOSE_PATH} ({close_size_mb:.2f} MB)")

# Final summary
print("\n" + "=" * 60)
print("📊 DOWNLOAD SUMMARY")
print("=" * 60)
print(f"  Symbol:       {symbol}")
print(f"  Timeframe:    {timeframe}")
print(f"  Total bars:   {len(df)}")
print(f"  Date range:   {df.index[0]} → {df.index[-1]}")
print(f"  Full OHLCV:   {FULL_PATH}")
print(f"  Close-only:   {CLOSE_PATH}")
print("=" * 60)

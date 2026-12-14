import os
from datetime import datetime

import numpy as np
import pandas as pd
import requests
import yfinance as yf

OUT_DIR = "output"
os.makedirs(OUT_DIR, exist_ok=True)

MIN_TURNOVER = 50_000_000   # 20日均成交金額 5,000 萬
TOP_N = 15


def get_stock_list():
    """從 FinMind 取得台股股票清單"""
    url = "https://api.finmindtrade.com/api/v4/data"
    params = {"dataset": "TaiwanStockInfo"}
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    data = r.json().get("data", [])
    df = pd.DataFrame(data)
    df["market"] = df["type"]
    df = df[df["stock_id"].astype(str).str.fullmatch(r"\d{4}")]
    df = df[df["type"].astype(str).str.contains("股票", na=False)]
    df = df.drop_duplicates("stock_id")
    return df[["stock_id", "stock_name", "market"]]


def to_yf_symbol(row):
    market = str(row["market"])
    suffix = ".TW" if "上市" in market else ".TWO"
    return f"{row['stock_id']}{suffix}"


def add_indicators(df):
    df = df.copy()
    close = df["Close"]
    volume = df["Volume"]

    for n in [5, 10, 20, 60]:
        df[f"MA{n}"] = close.rolling(n).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(6).mean()
    loss = (-delta.clip(upper=0)).rolling(6).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI6"] = 100 - 100 / (1 + rs)

    df["BIAS20"] = (close - df["MA20"]) / df["MA20"] * 100
    df["VOL_RATIO"] = volume / volume.rolling(5).mean()
    df["RET3"] = close.pct_change(3) * 100

    low20 = df["Low"].rolling(20).min()
    high20 = df["High"].rolling(20).max()
    df["LOW_POS20"] = (close - low20) / (high20 - low20) * 100

    df["TURNOVER"] = close * volume
    df["AVG_TURNOVER20"] = df["TURNOVER"].rolling(20).mean()

    return df


def screen_one(df):
    df = add_indicators(df)

    if len(df) < 80:
        return None

    last = df.iloc[-1]
    prev = df.iloc[-2]

    if pd.isna(last["AVG_TURNOVER20"]) or last["AVG_TURNOVER20"] < MIN_TURNOVER:
        return None

    conditions = [
        last["Close"] > last["Open"],          # 今日收紅K
        last["Close"] > prev["High"],          # 收盤過昨日高
        last["Close"] > last["MA5"],           # 站上5日線
        prev["RSI6"] < 25,                     # 前一日RSI低檔
        last["VOL_RATIO"] >= 1.2,              # 反彈帶量
        last["BIAS20"] <= -5,                  # 20日負乖離
        last["LOW_POS20"] <= 35,               # 近20日低位
        last["RET3"] <= -3,                    # 近3日跌深
    ]

    if not all(conditions):
        return None

    entry = float(last["Close"])
    stop = float(min(last["Low"], entry * 0.95))
    target1 = float(max(last["MA10"], entry * 1.03))
    target2 = float(max(last["MA20"], entry * 1.06))

    score = (
        abs(float(last["BIAS20"])) * 1.0
        + (25 - float(prev["RSI6"])) * 0.5
        + float(last["VOL_RATIO"]) * 2.0
        + abs(float(last["RET3"])) * 0.5
        + (35 - float(last["LOW_POS20"])) * 0.2
    )

    return {
        "score": round(score, 2),
        "進場參考": round(entry, 2),
        "停損": round(stop, 2),
        "目標1": round(target1, 2),
        "目標2": round(target2, 2),
        "收盤": round(entry, 2),
        "MA5": round(float(last["MA5"]), 2),
        "MA10": round(float(last["MA10"]), 2),
        "MA20": round(float(last["MA20"]), 2),
        "BIAS20(%)": round(float(last["BIAS20"]), 2),
        "RSI6": round(float(prev["RSI6"]), 2),
        "量比": round(float(last["VOL_RATIO"]), 2),
        "近3日漲跌(%)": round(float(last["RET3"]), 2),
        "20日均成交額(億)": round(float(last["AVG_TURNOVER20"]) / 100_000_000, 2),
        "資料日期": str(df.index[-1].date()),
    }


def download_batch(symbols):
    result = {}
    try:
        data = yf.download(
            symbols,
            period="6mo",
            interval="1d",
            group_by="ticker",
            auto_adjust=False,
            progress=False,
            threads=True,
        )
    except Exception:
        return result

    for symbol in symbols:
        try:
            if isinstance(data.columns, pd.MultiIndex):
                df = data[symbol].copy()
            else:
                df = data.copy()

            df = df.dropna(subset=["Close"])
            if len(df) >= 80:
                result[symbol] = df
        except Exception:
            continue

    return result


def market_is_ok():
    try:
        twii = yf.download("^TWII", period="3mo", interval="1d",
                           auto_adjust=False, progress=False)
        close = twii["Close"].dropna()
        return bool(close.iloc[-1] > close.rolling(5).mean().iloc[-1])
    except Exception:
        return None


def main():
    stocks = get_stock_list()
    stocks["symbol"] = stocks.apply(to_yf_symbol, axis=1)

    symbol_to_name = dict(zip(stocks["symbol"], stocks["stock_name"]))
    symbols = stocks["symbol"].drop_duplicates().tolist()

    rows = []
    batch_size = 40

    for i in range(0, len(symbols), batch_size):
        batch = symbols[i:i + batch_size]
        prices = download_batch(batch)

        for symbol, df in prices.items():
            result = screen_one(df)
            if result is None:
                continue

            result["股票代號"] = symbol.split(".")[0]
            result["股票名稱"] = symbol_to_name.get(symbol, "")
            rows.append(result)

    columns = [
        "股票代號", "股票名稱", "score", "資料日期",
        "進場參考", "停損", "目標1", "目標2",
        "收盤", "MA5", "MA10", "MA20",
        "BIAS20(%)", "RSI6", "量比", "近3日漲跌(%)",
        "20日均成交額(億)",
    ]

    if rows:
        out = pd.DataFrame(rows)
        out = out.sort_values("score", ascending=False).head(TOP_N)
    else:
        out = pd.DataFrame(columns=columns)

    out = out[columns]

    market_ok = market_is_ok()
    out["大盤站上5日線"] = market_ok

    path = os.path.join(OUT_DIR, "rebound_candidates.csv")
    out.to_csv(path, index=False, encoding="utf-8-sig")

    print(f"完成，共 {len(out)} 檔候選，輸出：{path}")
    if market_ok is False:
        print("警告：大盤未站上5日線，反彈策略建議降低部位。")

def download_batch(symbols):
    """批次下載日線資料，回傳 {symbol: DataFrame}"""
    result = {}

    try:
        data = yf.download(
            symbols,
            period="6mo",
            interval="1d",
            group_by="ticker",
            auto_adjust=False,
            progress=False,
            threads=True,
        )
    except Exception as e:
        print(f"批次下載失敗：{e}")
        return result

    for symbol in symbols:
        try:
            if isinstance(data.columns, pd.MultiIndex):
                df = data[symbol].copy()
            else:
                df = data.copy()

            df = df.dropna(subset=["Close"])

            if len(df) >= 80:
                result[symbol] = df

        except Exception:
            continue

    return result


def market_is_ok():
    """判斷加權指數是否站上 5 日線"""
    try:
        twii = yf.download(
            "^TWII",
            period="3mo",
            interval="1d",
            auto_adjust=False,
            progress=False,
        )

        close = twii["Close"].dropna()

        if len(close) < 5:
            return None

        ma5 = close.rolling(5).mean()
        return bool(close.iloc[-1] > ma5.iloc[-1])

    except Exception as e:
        print(f"大盤資料取得失敗：{e}")
        return None


def main():
    print("開始取得台股清單...")
    stocks = get_stock_list()

    stocks["symbol"] = stocks.apply(to_yf_symbol, axis=1)
    symbol_to_name = dict(zip(stocks["symbol"], stocks["stock_name"]))
    symbols = stocks["symbol"].drop_duplicates().tolist()

    print(f"共 {len(symbols)} 檔股票，開始下載與篩選...")

    rows = []
    batch_size = 40

    for i in range(0, len(symbols), batch_size):
        batch = symbols[i:i + batch_size]
        print(f"處理第 {i + 1}～{min(i + batch_size, len(symbols))} 檔...")

        prices = download_batch(batch)

        for symbol, df in prices.items():
            result = screen_one(df)

            if result is None:
                continue

            result["股票代號"] = symbol.split(".")[0]
            result["股票名稱"] = symbol_to_name.get(symbol, "")
            rows.append(result)

    columns = [
        "股票代號",
        "股票名稱",
        "score",
        "資料日期",
        "進場參考",
        "停損",
        "目標1",
        "目標2",
        "收盤",
        "MA5",
        "MA10",
        "MA20",
        "BIAS20(%)",
        "RSI6",
        "量比",
        "近3日漲跌(%)",
        "20日均成交額(億)",
    ]

    if rows:
        out = pd.DataFrame(rows)
        out = out.sort_values("score", ascending=False).head(TOP_N)
        out = out.reset_index(drop=True)
    else:
        out = pd.DataFrame(columns=columns)

    out = out.reindex(columns=columns)

    market_ok = market_is_ok()
    out["大盤站上5日線"] = market_ok

    path = os.path.join(OUT_DIR, "rebound_candidates.csv")
    out.to_csv(path, index=False, encoding="utf-8-sig")

    print(f"完成，共 {len(out)} 檔候選")
    print(f"輸出檔案：{path}")

    if market_ok is False:
        print("警告：大盤未站上 5 日線，反彈策略建議降低部位或暫停。")
    elif market_ok is None:
        print("提醒：大盤資料取得失敗，請人工確認大盤位置。")


if __name__ == "__main__":
    main()


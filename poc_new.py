import json
import os
import subprocess
import sys
import time
import urllib.parse
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

OKX_BASE_URLS = [
    "https://www.okx.com",
    "https://my.okx.com",
    "https://app.okx.com",
]
MAX_BATCH_SIZE = 100
TRIGGER_VOL_MULTIPLIER = 3
TRIGGER_MA_WINDOW = 5
MAX_TRIGGER_BATCHES = 100
HTTP_CONNECT_TIMEOUT = 10
HTTP_MAX_TIME = 20
HTTP_RETRIES = 2
ACTIVE_PROXY = None
DISABLE_PROXY = object()


def get_bangkok_time(ts_ms):
    return (datetime.utcfromtimestamp(ts_ms / 1000.0) + timedelta(hours=7)).strftime("%Y-%m-%d %H:%M:%S")


def build_curl_env():
    env = os.environ.copy()
    if not ACTIVE_PROXY:
        return env

    proxy = ACTIVE_PROXY.strip()
    lower = proxy.lower()

    # 清理旧代理变量，避免 HTTP/HTTPS/ALL_PROXY 冲突
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(k, None)

    # SOCKS 走 ALL_PROXY；HTTP/HTTPS 走 HTTP(S)_PROXY
    if lower.startswith(("socks5://", "socks5h://", "socks://")):
        env["ALL_PROXY"] = proxy
        env["all_proxy"] = proxy
    else:
        env["HTTP_PROXY"] = proxy
        env["HTTPS_PROXY"] = proxy
        env["http_proxy"] = proxy
        env["https_proxy"] = proxy

    # 本地地址不走代理（保险）
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    return env


def okx_public_get(path, params):
    query = urllib.parse.urlencode(params)
    errors = []

    for base_url in OKX_BASE_URLS:
        url = f"{base_url}{path}?{query}"
        for attempt in range(1, HTTP_RETRIES + 1):
            res = subprocess.run(
                [
                    "curl",
                    "-ksS",
                    "--connect-timeout",
                    str(HTTP_CONNECT_TIMEOUT),
                    "--max-time",
                    str(HTTP_MAX_TIME),
                    "-H",
                    "User-Agent: poc-okx-scanner/1.0",
                    url,
                ],
                capture_output=True,
                text=True,
                check=False,
                env=build_curl_env(),
            )

            if res.returncode != 0:
                errors.append(f"{base_url} 第 {attempt} 次失败: {res.stderr.strip() or '未知错误'}")
                time.sleep(0.5)
                continue

            if not res.stdout.strip():
                errors.append(f"{base_url} 第 {attempt} 次失败: OKX API 返回空响应")
                time.sleep(0.5)
                continue

            try:
                payload = json.loads(res.stdout)
            except json.JSONDecodeError as exc:
                errors.append(f"{base_url} 第 {attempt} 次失败: JSON 解析失败: {exc}")
                time.sleep(0.5)
                continue

            if payload.get("code") not in (None, "0"):
                raise RuntimeError(payload.get("msg") or "OKX API 返回异常")

            return payload.get("data", [])

    proxy_msg = ACTIVE_PROXY if ACTIVE_PROXY else "未启用"
    raise RuntimeError(
        "OKX 公共接口请求失败，已尝试所有官方域名。\n"
        f"当前代理: {proxy_msg}\n"
        "提示: 如当前网络无法直连 OKX，请先启动代理后使用 "
        "--proxy http://127.0.0.1:1082（或你的实际端口）；如需强制直连可使用 --no-proxy。\n"
        + "\n".join(errors)
    )


def parse_proxy_arg(argv):
    for idx, arg in enumerate(argv):
        if arg == "--no-proxy":
            return DISABLE_PROXY

        if arg == "--proxy":
            if idx + 1 >= len(argv):
                raise RuntimeError("参数 --proxy 后面必须跟代理地址，例如 http://127.0.0.1:1082")
            return argv[idx + 1]

        if arg.startswith("--proxy="):
            proxy = arg.split("=", 1)[1].strip()
            if not proxy:
                raise RuntimeError("参数 --proxy 不能为空")
            return proxy

    return None


def detect_proxy(argv):
    cli_proxy = parse_proxy_arg(argv)
    if cli_proxy is DISABLE_PROXY:
        return None
    if cli_proxy:
        return cli_proxy

    for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        value = os.environ.get(key, "").strip()
        if value:
            return value

    return None


def candles_to_df(candles):
    columns = ["ts", "open", "high", "low", "close", "vol", "volCcy", "volCcyQuote", "confirm"]
    df = pd.DataFrame(candles, columns=columns)
    df["confirm"] = df["confirm"].astype(str)
    df = df.loc[df["confirm"] == "1"].copy()
    for column in columns[:-1]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df.sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)


def find_latest_trigger(inst_id):
    candles = []
    seen_ts = set()
    after = None

    for _ in range(MAX_TRIGGER_BATCHES):
        params = {"instId": inst_id, "bar": "15m", "limit": str(MAX_BATCH_SIZE)}
        if after is not None:
            params["after"] = str(after)

        batch = okx_public_get("/api/v5/market/history-candles", params)
        if not batch:
            break

        for candle in batch:
            ts = int(candle[0])
            if str(candle[-1]) != "1" or ts in seen_ts:
                continue
            seen_ts.add(ts)
            candles.append(candle)

        df = candles_to_df(candles)
        if len(df) > TRIGGER_MA_WINDOW:
            # OKX 的 vol 是合约张数，点火检测和近似 POC 使用同一单位。
            df["vol_ma"] = df["vol"].shift(1).rolling(window=TRIGGER_MA_WINDOW).mean()
            triggers = df.loc[
                (df["vol"] > df["vol_ma"] * TRIGGER_VOL_MULTIPLIER)
                & df[["open", "close"]].apply(np.isfinite).all(axis=1)
            ]
            if not triggers.empty:
                return triggers.iloc[-1]

        oldest_ts = min(int(candle[0]) for candle in batch)
        after = oldest_ts - 1

    return None


def fetch_1m_data_since(inst_id, start_ts):
    candles = []
    seen_ts = set()
    after = None

    while True:
        params = {"instId": inst_id, "bar": "1m", "limit": str(MAX_BATCH_SIZE)}
        if after is not None:
            params["after"] = str(after)

        batch = okx_public_get("/api/v5/market/history-candles", params)
        if not batch:
            break

        for candle in batch:
            ts = int(candle[0])
            if str(candle[-1]) != "1" or ts < start_ts or ts in seen_ts:
                continue
            seen_ts.add(ts)
            candles.append(candle)

        oldest_ts = min(int(candle[0]) for candle in batch)
        if oldest_ts <= start_ts:
            break
        after = oldest_ts - 1

    return candles_to_df(candles)


def compute_approximate_poc(df_1m):
    if df_1m.empty:
        return None

    candles = df_1m[["low", "high", "vol"]].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(candles).all(axis=1) & (candles["high"] >= candles["low"]) & (candles["vol"] > 0)
    candles = candles.loc[valid]
    if candles.empty:
        return None

    price_min = candles["low"].min()
    price_max = candles["high"].max()
    if price_min == price_max:
        return float(price_min)

    edges = np.linspace(price_min, price_max, 150)
    profile = np.zeros(len(edges) - 1)
    # 按最大成交量归一化，避免累加溢出，同时保留价格箱之间的相对权重。
    scale = candles["vol"].max()
    for row in candles.itertuples(index=False):
        weight = row.vol / scale
        if row.low == row.high:
            index = np.searchsorted(edges, row.low, side="right") - 1
            profile[min(index, len(profile) - 1)] += weight
            continue

        covered = (edges[:-1] < row.high) & (edges[1:] > row.low)
        profile[covered] += weight / covered.sum()

    index = int(np.argmax(profile))
    return float(edges[index] / 2 + edges[index + 1] / 2)


def ignition_candle_direction(open_price, close_price):
    if close_price > open_price:
        return "UP_CANDLE"
    if close_price < open_price:
        return "DOWN_CANDLE"
    return "DOJI"


def run_scanner():
    global ACTIVE_PROXY
    ACTIVE_PROXY = detect_proxy(sys.argv[1:])

    print("=" * 50 + "\nPOC 点火点扫描器\n" + "=" * 50)
    print(f"代理状态: {ACTIVE_PROXY or '未启用'}")
    coin = input("请输入币名 (如 RIVER): ").strip().upper()
    if not coin:
        print("❌ 币名不能为空。")
        return

    inst_id = f"{coin}-USDT-SWAP"

    try:
        trigger = find_latest_trigger(inst_id)
        if trigger is None:
            print("❌ 最近未扫描到点火点。")
            return

        start_ts = int(trigger["ts"])
        direction = ignition_candle_direction(trigger["open"], trigger["close"])

        df_1m = fetch_1m_data_since(inst_id, start_ts)
        if df_1m.empty:
            print("❌ 点火点之后没有拿到足够的 1 分钟数据，无法计算近似POC。")
            return

        poc = compute_approximate_poc(df_1m)
        if poc is None:
            print("❌ 没有有效的 1 分钟成交量数据，无法计算近似POC。")
            return
        latest = df_1m.iloc[-1]
        current_price = float(latest["close"])

        print("\n========== 扫描结果 ==========")
        print(f"交易对: {inst_id}")
        print(f"点火时间(UTC+7): {get_bangkok_time(start_ts)}")
        print(f"点火K线方向: {direction}")
        print(f"近似POC: {poc:.6f}")
        print(f"最新价: {current_price:.6f}")
        if poc != 0:
            print(f"偏离: {(current_price - poc) / poc * 100:.2f}%")
        print("==============================")

    except Exception as e:
        print(f"❌ 运行错误: {e}")


if __name__ == "__main__":
    run_scanner()

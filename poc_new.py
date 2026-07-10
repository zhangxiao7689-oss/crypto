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
    rows = []
    for candle in candles:
        rows.append([
            int(candle[0]),
            float(candle[1]),
            float(candle[2]),
            float(candle[3]),
            float(candle[4]),
            float(candle[6]),
        ])
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "vol"])
    if df.empty:
        return df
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
            if ts in seen_ts:
                continue
            seen_ts.add(ts)
            candles.append(candle)

        df = candles_to_df(candles)
        if len(df) >= TRIGGER_MA_WINDOW:
            df["vol_ma"] = df["vol"].rolling(window=TRIGGER_MA_WINDOW).mean()
            triggers = df[df["vol"] > df["vol_ma"] * TRIGGER_VOL_MULTIPLIER]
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
            if ts < start_ts or ts in seen_ts:
                continue
            seen_ts.add(ts)
            candles.append(candle)

        oldest_ts = min(int(candle[0]) for candle in batch)
        if oldest_ts <= start_ts:
            break
        after = oldest_ts - 1

    return candles_to_df(candles)


def compute_poc(df_1m):
    price_min = df_1m["low"].min()
    price_max = df_1m["high"].max()
    if price_min == price_max:
        return price_min

    bins = np.linspace(price_min, price_max, 150)
    v_profile = np.zeros(len(bins) - 1)

    for row in df_1m.itertuples():
        mask = (bins[:-1] < row.high) & (bins[1:] > row.low)
        if mask.any():
            v_profile[mask] += row.vol / mask.sum()

    max_idx = int(np.argmax(v_profile))
    return (bins[max_idx] + bins[max_idx + 1]) / 2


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
        direction = "LONG" if trigger["close"] > trigger["open"] else "SHORT"

        df_1m = fetch_1m_data_since(inst_id, start_ts)
        if df_1m.empty:
            print("❌ 点火点之后没有拿到足够的 1 分钟数据，无法计算 POC。")
            return

        poc = compute_poc(df_1m)
        latest = df_1m.iloc[-1]
        current_price = float(latest["close"])

        print("\n========== 扫描结果 ==========")
        print(f"交易对: {inst_id}")
        print(f"点火时间(UTC+7): {get_bangkok_time(start_ts)}")
        print(f"方向: {direction}")
        print(f"POC: {poc:.6f}")
        print(f"最新价: {current_price:.6f}")
        print(f"偏离: {(current_price - poc) / poc * 100:.2f}%")
        print("==============================")

    except Exception as e:
        print(f"❌ 运行错误: {e}")


if __name__ == "__main__":
    run_scanner()

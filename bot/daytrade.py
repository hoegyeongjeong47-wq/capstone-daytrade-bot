import csv
import json
import os
import threading
import time
from datetime import datetime, time as dtime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv

from client import TossClient, make_client_order_id

load_dotenv()

# ============================================================
# 1. 기본 설정 (.env 공유)
# ============================================================
TRADING_MODE = os.getenv("TRADING_MODE", "paper").lower()
IGNORE_SYMBOLS = {
    s.strip().upper()
    for s in os.getenv("IGNORE_SYMBOLS", "").split(",")
    if s.strip()
}

# 비율 기반 동적 예산 설정 (시장가 수수료·슬리피지 버퍼 2% 제외, 전체 시드의 98% 사용)
DAYTRADE_BUDGET_RATIO = float(os.getenv("DAYTRADE_BUDGET_RATIO", "0.98"))
PAPER_INITIAL_USD = float(os.getenv("PAPER_INITIAL_USD", "100"))

# 조건부 시장 필터 예외 기준 (QQQ <= VWAP 약세장일 때만 적용)
# v2(캡스톤, 2026-12-01 Claude x Gemini 토론 합의): 약세장 예외는 기본 비활성화.
#   실거래에서 페니스탁 손절이 -3.5% 설정보다 크게(-10.4%, -5.2%) 밀렸기 때문.
BEAR_MARKET_EXCEPTION = False
PENNY_STOCK_MAX_PRICE = 5.0   # (예외 활성화 시) $1.00 ~ $5.00 페니스탁 예외 허용
SURGE_EXCEPTION_RET = 0.10    # (예외 활성화 시) 당일 시가 대비 +10% 이상 급등주 예외 허용
EXCLUDE_ETF = True            # v2: 레버리지/인버스 등 ETF·ETN 진입 제외 (토스 securityType 기준)
EXCLUDED_SECURITY_TYPES = {"ETF", "FOREIGN_ETF", "ETN"}

# 리스크 및 슬롯 설정
MAX_POSITIONS = 2             # 최대 동시 보유 종목 수 (동적 예산 / 2씩 진입)
MAX_TRADES_PER_DAY = 2        # 하루 최대 신규 진입 횟수 (v2: 5 -> 2, research REPORT 권고)
DAILY_LOSS_LIMIT = -0.03      # 일일 손실 한도 (-3%)
MIN_ORDER_USD = 5.0
PAPER_COMMISSION_RATE = 0.001

# 급락/슬리피지 방어 필터 및 진입·청산 파라미터
MIN_PRICE = 5.00              # v2: $5 미만 저가주 차단 (기존 $1.00)
MIN_DOLLAR_VOL = 2_000_000    # 당일 최소 누적 거래대금 ($2M)
MAX_ATR_PCT = 0.04            # 5분봉 ATR이 현재가의 4% 초과인 과변동 종목 차단
MAX_VWAP_EXT_PCT = 0.05       # VWAP 대비 +5% 초과 이격 시 꼭대기 추격 매수 차단
MAX_CHASE_PCT = 0.02          # 주문 직전 실시간 가격이 신호가 대비 +2% 초과 급등 시 취소
MAX_BAR_AGE_SEC = 720         # 완성봉(iloc[-2]) 시작시각이 현재보다 12분 초과 시 오래된 봉으로 스킵
MIN_INTRADAY_RET = 0.02       # 상승장 기본 시가 대비 최소 상승률 (+2.0%)
ROLLING_BARS = 12             # 롤링 고가/거래량 기준 (당일 5분봉 최대 12개 = 1시간)
VOL_MULT = 3.0                # 당일 직전 평균 거래량 대비 배수 (v2: 1.5 -> 3.0, research REPORT 권고)
ATR_STOP_MULT = 1.5           # 5분봉 ATR 손절 배수
MAX_STOP_PCT = 0.035          # 시장가 슬리피지 감안 선제 손절 상한 (-3.5%)
RR_TARGET = 2.0               # 목표 손익비 (2R)
MIN_TARGET_PCT = 0.04         # 최소 익절 목표 (+4.0% 보장)
TRAILING_ACTIVATE_PCT = 0.02  # +2.0% 이상 도달 시 트레일링 활성화
TRAILING_FEE_BUFFER = 0.003   # 본절 스탑 시 왕복 수수료 감안 (+0.3%)
TRAILING_PULLBACK_PCT = 0.015 # 트레일링 활성 후 고점 대비 -1.5% 밀리면 익절

# 동기화 보호 / 워치독 / 재시도 쿨다운
SYNC_GRACE_SEC = 120          # 매수 후 120초 이내 포지션은 잔고 동기화 삭제 제외
SYNC_MISS_THRESHOLD = 2       # 연속 2회 계좌 미보유 시에만 유령 포지션 삭제
SELL_RETRY_COOLDOWN_SEC = 30  # 매도 미체결/실패 시 재시도 쿨다운
WATCHDOG_TIMEOUT_SEC = 30     # 감시 스레드 30초 이상 무응답 시 경고 알림

# 랭킹 및 스레드 주기
RANKING_REFRESH_SEC = 300     # 5분마다 토스 거래대금 상위 100위 재수집
RANKING_COUNT = 100
CACHE_REFRESH_SEC = 60        # 백그라운드 캐시(VWAP/세션/잔고/워치독) 주기 (60초)
CHECK_INTERVAL_SEC = 300      # 전체 워치리스트 스캔/진입 주기 (5분)
POSITION_CHECK_SEC = 5        # 보유 포지션 실시간 가격 감시 주기 (5초)

# 정규장 / 확정 조기 마감일(13:00 ET 마감) 시간 설정
NO_NEW_ENTRY_TIME = dtime(11, 0)        # research 변경: 14:00 -> 11:00
FORCE_CLOSE_TIME = dtime(14, 50)
EARLY_NO_NEW_ENTRY_TIME = dtime(11, 0)  # research 변경: 12:00 -> 11:00
EARLY_FORCE_CLOSE_TIME = dtime(12, 50)
EARLY_CLOSE_DATES = {
    "2026-11-27",  # 추수감사절 다음 날 (블랙프라이데이)
    "2026-12-24",  # 크리스마스 이브
}

STATE_FILE = "daytrade_live_state.json" if TRADING_MODE == "live" else "daytrade_paper_state.json"
TRADES_CSV = "daytrade_live_trades.csv" if TRADING_MODE == "live" else "daytrade_paper_trades.csv"
SIGNALS_CSV = "daytrade_signals.csv"

# v2 캡스톤 분석용 데이터 기록 (매매 로직에는 영향 없음)
BARS_ARCHIVE_DIR = "bars_archive"          # 날짜별 5분봉 스냅샷 (스캔마다 덮어씀)
REGIME_CSV = "daily_regime.csv"            # 날짜별 장세 라벨 (QQQ 20일선, VIX)
STRATEGY_VERSION = "v2-capstone"

MAIN_LIVE_META_FILE = "position_meta.json"
MAIN_PAPER_STATE_FILE = "paper_state.json"

# 뉴스 위험 신호 (장 시작 전 예약 작업이 생성하는 risk_flags.json)
# - 이 파일은 '진입을 줄이는' 방향으로만 작동합니다. 손절/익절/청산 로직은 절대 바꾸지 않습니다.
RISK_FLAGS_FILE = os.getenv("RISK_FLAGS_FILE", "risk_flags.json")
RISK_MIN_BUDGET_MULT = 0.25   # 예산 축소 하한 (최대 75%까지만 줄임, 늘리는 건 불가)
RISK_MAX_WINDOWS = 4          # 신규 진입 금지 시간대 최대 개수
RISK_MAX_WINDOW_MIN = 120     # 금지 시간대 1개당 최대 길이 (분)
RISK_MAX_BLOCKED = 30         # 진입 금지 종목 최대 개수

DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

FALLBACK_WATCHLIST = [
    "NVDA", "TSLA", "AAPL", "AMD", "PLTR", "MSTR", "COIN", "SMCI",
    "RKLB", "IONQ", "HIMS", "SOFI", "HOOD", "RDDT", "MRVL", "MU"
]

state_lock = threading.Lock()
stop_event = threading.Event()
pending_sell_syms: set[str] = set()
sell_cooldown_until: dict[str, float] = {}

runtime_cache = {
    "last_ranking_ts": 0.0,
    "watchlist": list(FALLBACK_WATCHLIST),
    "session": {"regular_open": True, "fractional_open": True},
    "vwap_cache": {},         # {sym: {"vwap": float, "close": float, "ts": float}}
    "latest_prices": {},
    "last_monitor_ok_ts": time.time(),
    "last_watchdog_alert_ts": 0.0,
    "risk_flags": None,        # 정규화된 위험 신호
    "risk_flags_key": None,    # (mtime, 날짜) 캐시 키
    "risk_flags_notice": "",   # 같은 안내를 반복 알림하지 않기 위한 마지막 안내
    "security_types": {},      # {sym: securityType} 토스 종목정보 캐시 (ETF 제외용)
    "regime_logged_date": "",  # daily_regime.csv 기록 완료 날짜
}

try:
    from zoneinfo import ZoneInfo
    ET = ZoneInfo("America/New_York")
    KST = ZoneInfo("Asia/Seoul")
except Exception:
    ET = timezone(timedelta(hours=-5))
    KST = timezone(timedelta(hours=9))


# ============================================================
# 2. 알림 / 파일 / 소유권 / 동적 랭킹 유틸
# ============================================================
def now_et() -> datetime:
    return datetime.now(ET)


def kst_stamp() -> str:
    return datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S")


def get_session_cutoffs(today_et_str: str) -> tuple[dtime, dtime]:
    if today_et_str in EARLY_CLOSE_DATES:
        return EARLY_NO_NEW_ENTRY_TIME, EARLY_FORCE_CLOSE_TIME
    return NO_NEW_ENTRY_TIME, FORCE_CLOSE_TIME


def send_alert(message: str):
    if DISCORD_WEBHOOK_URL:
        try:
            requests.post(DISCORD_WEBHOOK_URL, json={"content": message[:1900]}, timeout=5)
        except Exception as e:
            print(f"[알림 오류 - Discord] {e}")
    if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID:
        try:
            url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
            requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": message[:4000]}, timeout=5)
        except Exception as e:
            print(f"[알림 오류 - Telegram] {e}")


def load_json(path: str, default: dict) -> dict:
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[경고] JSON 로드 실패({path}), 기본값 사용: {e}")
    return dict(default)


def save_json(path: str, data: dict):
    """Atomic write: 저장 중 강제 종료 시 파일 깨짐 방지"""
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def calc_stop_and_target(base_price: float, vwap: float, atr: float) -> tuple[float, float]:
    """진입가(또는 실제 체결가) 기준으로 손절가와 목표가(2R 또는 최소 +4%) 계산"""
    atr_stop = base_price - ATR_STOP_MULT * atr
    max_loss_stop = base_price * (1.0 - MAX_STOP_PCT)
    stop_price = max(vwap, atr_stop, max_loss_stop)
    if base_price - stop_price < base_price * 0.005:
        stop_price = max(atr_stop, max_loss_stop)
    if stop_price >= base_price:
        stop_price = max_loss_stop

    risk_per_share = base_price - stop_price
    rr_target_price = base_price + RR_TARGET * risk_per_share
    min_target_price = base_price * (1.0 + MIN_TARGET_PCT)
    target_price = max(rr_target_price, min_target_price)
    return stop_price, target_price


def new_position(qty: float, price: float, cost_usd: float, stop_price: float, target_price: float, ts_kst_str: str) -> dict:
    return {
        "qty": qty, "entry_price": price, "high_price": price,
        "cost_usd": cost_usd, "stop_price": stop_price, "target_price": target_price,
        "trailing_active": False, "entry_time": ts_kst_str, "entry_ts": time.time(),
        "missing_sync_count": 0,
    }


def record_buy(state: dict, sym: str, pos: dict, vwap: float):
    """체결된 매수를 상태/캐시에 반영하고 저장 (state_lock 보유 상태에서 호출)"""
    state["positions"][sym] = pos
    runtime_cache["latest_prices"][sym] = pos["entry_price"]
    runtime_cache["vwap_cache"][sym] = {"vwap": vwap, "close": pos["entry_price"], "ts": time.time()}
    state["traded_today"].append(sym)
    state["trades_count_today"] += 1
    save_json(STATE_FILE, state)


def calc_budget(state: dict, buying_power: float, risk_mult: float) -> tuple[float, float, float]:
    """(동적 예산, 가용 현금, 일일 손익률) 계산. 시작 자산이 비어 있으면 동적 예산으로 초기화."""
    used_budget = sum(float(p["cost_usd"]) for p in state["positions"].values())
    dynamic_budget = (buying_power + used_budget) * DAYTRADE_BUDGET_RATIO * risk_mult
    available_cash = min(buying_power, max(0.0, dynamic_budget - used_budget))
    if state.get("daily_start_equity", 0.0) <= 0:
        state["daily_start_equity"] = max(1.0, dynamic_budget)
    unrealized_pnl = sum(
        (runtime_cache["latest_prices"].get(s, float(p["entry_price"])) - float(p["entry_price"])) * float(p["qty"])
        for s, p in state["positions"].items()
    )
    daily_pnl_pct = (float(state["daily_realized_pnl"]) + unrealized_pnl) / max(1.0, float(state["daily_start_equity"]))
    return dynamic_budget, available_cash, daily_pnl_pct


def get_main_bot_symbols() -> set[str]:
    """main.py / single.py가 보유 중인 종목 조회 (절대 침범 금지)"""
    if TRADING_MODE == "live":
        syms = {s.upper() for s in load_json(MAIN_LIVE_META_FILE, {}).keys()}
    else:
        syms = {s.upper() for s in load_json(MAIN_PAPER_STATE_FILE, {}).get("holdings", {}).keys()}
    single_pos = load_json(f"single_{TRADING_MODE}_state.json", {}).get("position")
    if single_pos:
        syms.add(single_pos["symbol"].upper())
    return syms


def _extract_held_details(account_holdings: dict | None) -> dict[str, dict]:
    """실계좌 잔고에서 보유 수량 > 0인 종목의 수량/평단가 추출"""
    held: dict[str, dict] = {}
    if not isinstance(account_holdings, dict):
        return held
    for raw_sym, info in account_holdings.items():
        sym = str(raw_sym).strip().upper()
        if not sym:
            continue
        if isinstance(info, dict):
            qty = float(info.get("quantity") or info.get("qty") or info.get("holdQuantity") or 0.0)
            avg_px = float(
                info.get("averagePrice") or info.get("avgPrice") or info.get("purchasePrice")
                or info.get("currentPrice") or info.get("price") or 0.0
            )
            if qty > 0:
                held[sym] = {"qty": qty, "avg_price": avg_px}
        elif isinstance(info, (int, float)):
            if float(info) > 0:
                held[sym] = {"qty": float(info), "avg_price": 0.0}
    return held


def sync_live_positions_with_account(state: dict, account_holdings: dict | None) -> bool:
    """
    LIVE 모드 잔고 동기화:
    1) 고아 포지션 자동 복구 (traded_today + 실계좌 보유 + state 미등록 + 보호대상 아님)
    2) 빈 응답({})일 때는 API 일시 오류로 간주해 기존 포지션 삭제 보류
    3) 신규 매수 120초 유예 + 연속 2회 미보유 시에만 유령 포지션 삭제
    """
    if TRADING_MODE != "live" or account_holdings is None:
        return False

    held_details = _extract_held_details(account_holdings)
    held_syms = set(held_details.keys())
    positions = state.get("positions") or {}
    now_ts = time.time()
    changed = False

    # 1) 고아 포지션 자동 복구
    main_symbols = get_main_bot_symbols()
    traded_today_set = {s.upper() for s in state.get("traded_today", [])}
    ts_kst_str = kst_stamp()

    for sym, info in held_details.items():
        if (
            sym in traded_today_set
            and sym not in positions
            and sym not in main_symbols
            and sym not in IGNORE_SYMBOLS
            and sym not in pending_sell_syms
        ):
            qty = info["qty"]
            avg_px = info["avg_price"] or runtime_cache["latest_prices"].get(sym, 0.0)
            if avg_px > 0 and qty > 0:
                stop_px = avg_px * (1.0 - MAX_STOP_PCT)
                target_px = avg_px * (1.0 + MIN_TARGET_PCT)
                positions[sym] = new_position(qty, avg_px, qty * avg_px, stop_px, target_px, ts_kst_str)
                changed = True
                warn = (
                    f"[고아 포지션 자동 복구] {sym} {qty:.6f}주 @ ${avg_px:.4f} -> "
                    f"기본 손절(${stop_px:.4f}) / 목표(${target_px:.4f}) 재등록"
                )
                print(" ", warn)
                send_alert(warn)

    # 2) 빈 응답({}) 방어: 보유 포지션이 있는데 API가 빈 dict를 주면 삭제 카운트 생략
    if not held_syms and positions:
        print("  [경고] get_holdings() 빈 응답({}) 감지 -> API 일시 오류 가능성으로 포지션 삭제 보류")
        if changed:
            state["positions"] = positions
            save_json(STATE_FILE, state)
        return changed

    # 3) 유령 포지션 정리 (120초 유예 + 연속 2회 미보유)
    for sym in list(positions.keys()):
        pos = positions[sym]
        if sym.upper() in held_syms:
            if pos.get("missing_sync_count", 0) != 0:
                pos["missing_sync_count"] = 0
                changed = True
            continue

        entry_ts = float(pos.get("entry_ts", 0.0))
        if entry_ts > 0 and (now_ts - entry_ts) < SYNC_GRACE_SEC:
            continue

        miss_cnt = int(pos.get("missing_sync_count", 0)) + 1
        pos["missing_sync_count"] = miss_cnt
        changed = True

        if miss_cnt >= SYNC_MISS_THRESHOLD:
            del positions[sym]
            runtime_cache["latest_prices"].pop(sym, None)
            runtime_cache["vwap_cache"].pop(sym, None)
            print(f"  [포지션 동기화] 연속 {miss_cnt}회 계좌 미보유 확인 -> 제거: {sym}")

    if changed:
        state["positions"] = positions
        save_json(STATE_FILE, state)
    return changed


def refresh_dynamic_watchlist(client: TossClient | None):
    """토스증권 실시간 거래대금 상위 100위 갱신"""
    now_ts = time.time()
    if now_ts - runtime_cache["last_ranking_ts"] < RANKING_REFRESH_SEC or client is None:
        return

    try:
        res = client.get_rankings(
            market_country="US",
            ranking_type="TOSS_SECURITIES_TRADING_AMOUNT",
            duration="1d",
            count=RANKING_COUNT,
            exclude_caution=False,
        )
        rankings = res.get("rankings", [])
        symbols = [
            item["symbol"].strip().upper()
            for item in rankings
            if item.get("symbol")
        ]
        if symbols:
            runtime_cache["watchlist"] = list(dict.fromkeys(symbols))
            runtime_cache["last_ranking_ts"] = now_ts
            print(f"  [동적 랭킹 갱신] 토스 거래대금 상위 {len(runtime_cache['watchlist'])}종목 로드 완료 (상위: {', '.join(runtime_cache['watchlist'][:8])})")
    except Exception as e:
        print(f"  [경고] 토스 랭킹 조회 실패(기존 리스트 유지): {e}")


def load_state(today_et_str: str) -> dict:
    default_start_eq = 0.0 if TRADING_MODE == "live" else PAPER_INITIAL_USD * DAYTRADE_BUDGET_RATIO
    state = load_json(STATE_FILE, {
        "date": today_et_str,
        "cash": PAPER_INITIAL_USD,
        "daily_start_equity": default_start_eq,
        "positions": {},
        "traded_today": [],
        "trades_count_today": 0,
        "daily_realized_pnl": 0.0,
    })

    if state.get("date") != today_et_str:
        state["date"] = today_et_str
        state["traded_today"] = []
        state["trades_count_today"] = 0
        state["daily_realized_pnl"] = 0.0
        if TRADING_MODE == "paper":
            total_paper = state["cash"] + sum(
                p["qty"] * p["entry_price"] for p in state["positions"].values()
            )
            state["daily_start_equity"] = max(1.0, total_paper * DAYTRADE_BUDGET_RATIO)
        else:
            state["daily_start_equity"] = 0.0
    return state


def _migrate_csv_headers(path: str, headers: list):
    """기존 CSV의 헤더가 새 헤더와 다르면, 기존 행을 보존한 채 새 헤더로 다시 저장 (빈 칸으로 채움)"""
    try:
        with open(path, "r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            old_headers = reader.fieldnames or []
            if old_headers == headers:
                return
            rows = list(reader)
        merged = list(headers) + [h for h in old_headers if h not in headers]
        backup = path + ".bak"
        if not os.path.exists(backup):
            with open(path, "r", encoding="utf-8-sig") as src, open(backup, "w", encoding="utf-8-sig") as dst:
                dst.write(src.read())
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=merged, extrasaction="ignore")
            writer.writeheader()
            for r in rows:
                writer.writerow({h: r.get(h, "") for h in merged})
        print(f"  [CSV] {path} 헤더를 새 컬럼 구조로 변환했습니다 (원본 백업: {backup})")
    except Exception as e:
        print(f"  [CSV 헤더 변환 실패] {path}: {e}")


def append_csv(path: str, headers: list, row: dict):
    file_exists = os.path.exists(path) and os.path.getsize(path) > 0
    if file_exists:
        _migrate_csv_headers(path, headers)
        with open(path, "r", newline="", encoding="utf-8-sig") as f:
            headers = next(csv.reader(f), headers) or headers
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=headers, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow({h: row.get(h, "") for h in headers})


def log_signal(ts_kst: str, symbol: str, price: float, vwap: float, ret: float, status: str):
    append_csv(
        SIGNALS_CSV,
        ["timestamp_kst", "mode", "symbol", "price", "vwap", "intraday_ret_pct", "status"],
        {
            "timestamp_kst": ts_kst,
            "mode": TRADING_MODE,
            "symbol": symbol,
            "price": round(price, 4),
            "vwap": round(vwap, 4),
            "intraday_ret_pct": round(ret * 100, 2),
            "status": status,
        },
    )


def log_trade(row: dict):
    headers = [
        "timestamp_kst", "mode", "symbol", "side", "qty", "entry_price",
        "exit_price", "pnl_usd", "pnl_pct", "reason",
        "stop_price", "target_price", "high_price", "trailing_active",
        "risk_level", "risk_tags",
        # v2 분석용: 신호가/트리거가 대비 실제 체결가 차이(슬리피지), 장세, 전략 버전
        "signal_price", "slippage_pct", "market_bullish", "qqq_vwap_gap_pct", "version",
    ]
    row.setdefault("version", STRATEGY_VERSION)
    append_csv(TRADES_CSV, headers, row)


def slippage_pct(side: str, ref_price: float, fill_price: float) -> float | str:
    """불리한 방향을 +로 표시 (매수: 신호가보다 비싸게, 매도: 트리거가보다 싸게 체결)"""
    if not ref_price or not fill_price:
        return ""
    raw = (fill_price / ref_price - 1.0) * 100
    return round(raw if side == "BUY" else -raw, 4)


def filter_excluded_securities(client: TossClient | None, symbols: list[str]) -> list[str]:
    """ETF/ETN(레버리지·인버스 포함) 제외. 조회 실패 시 해당 종목은 이번 스캔에서만 그대로 둠."""
    if not EXCLUDE_ETF or client is None or not symbols:
        return symbols
    cache = runtime_cache["security_types"]
    unknown = [s for s in symbols if s not in cache]
    if unknown:
        try:
            info = client.get_stocks_info(unknown)
            for s in unknown:
                item = info.get(s) or {}
                cache[s] = str(item.get("securityType") or "")
        except Exception as e:
            print(f"  [경고] 종목정보 조회 실패(ETF 필터 이번 스캔 생략 종목 {len(unknown)}개): {e}")
    excluded = [s for s in symbols if cache.get(s) in EXCLUDED_SECURITY_TYPES]
    if excluded:
        print(f"  -> [ETF 제외] {len(excluded)}종목 ({', '.join(excluded[:8])}{' ...' if len(excluded) > 8 else ''})")
    return [s for s in symbols if cache.get(s) not in EXCLUDED_SECURITY_TYPES]


def archive_intraday_bars(intraday_map: dict, today_et_str: str):
    """보고서/재검증용 5분봉 스냅샷 저장 (실패해도 매매에는 영향 없음)"""
    try:
        os.makedirs(BARS_ARCHIVE_DIR, exist_ok=True)
        path = os.path.join(BARS_ARCHIVE_DIR, f"{today_et_str}.pkl")
        tmp = path + ".tmp"
        pd.to_pickle({s: df for s, df in intraday_map.items() if df is not None and not df.empty}, tmp)
        os.replace(tmp, path)
    except Exception as e:
        print(f"  [기록 실패] 5분봉 저장: {e}")


def log_daily_regime(today_et_str: str):
    """하루 1회 장세 라벨 기록: QQQ 전일 종가의 20일선 대비 위치, VIX 전일 종가"""
    if runtime_cache["regime_logged_date"] == today_et_str:
        return
    try:
        d = yf.download(["QQQ", "^VIX"], period="3mo", interval="1d", auto_adjust=True, progress=False)["Close"]
        d = d[d.index.strftime("%Y-%m-%d") < today_et_str].dropna()
        qqq, vix = d["QQQ"], d["^VIX"]
        sma20 = qqq.rolling(20).mean()
        append_csv(
            REGIME_CSV,
            ["date_et", "qqq_prev_close", "qqq_sma20", "qqq_above_sma20", "vix_prev_close", "version"],
            {
                "date_et": today_et_str,
                "qqq_prev_close": round(float(qqq.iloc[-1]), 2),
                "qqq_sma20": round(float(sma20.iloc[-1]), 2),
                "qqq_above_sma20": bool(qqq.iloc[-1] > sma20.iloc[-1]),
                "vix_prev_close": round(float(vix.iloc[-1]), 2),
                "version": STRATEGY_VERSION,
            },
        )
        runtime_cache["regime_logged_date"] = today_et_str
    except Exception as e:
        print(f"  [기록 실패] 장세 라벨: {e}")


def log_sell(ts_kst_str: str, sym: str, pos: dict, qty: float, exit_price: float, pnl_usd: float, pnl_pct: float, reason: str,
             trigger_price: float | None = None):
    log_trade({
        "signal_price": round(trigger_price, 4) if trigger_price else "",
        "slippage_pct": slippage_pct("SELL", trigger_price, exit_price) if trigger_price else "",
        "timestamp_kst": ts_kst_str, "mode": TRADING_MODE, "symbol": sym, "side": "SELL",
        "qty": round(qty, 6), "entry_price": round(float(pos["entry_price"]), 4),
        "exit_price": round(exit_price, 4), "pnl_usd": round(pnl_usd, 2),
        "pnl_pct": round(pnl_pct, 2), "reason": reason,
        "stop_price": round(float(pos.get("stop_price", 0) or 0), 4),
        "target_price": round(float(pos.get("target_price", 0) or 0), 4),
        "high_price": round(float(pos.get("high_price", 0) or 0), 4),
        "trailing_active": bool(pos.get("trailing_active", False)),
    })


def fetch_order_execution(client: TossClient, order_id: str, max_wait_sec: int = 12) -> dict:
    url = f"{client.base_url}/api/v1/orders/{order_id}"
    last_order = {}
    for _ in range(max(1, max_wait_sec // 2)):
        time.sleep(2)
        try:
            res = client._request("GET", url, include_account=True)
            if res.ok:
                last_order = res.json().get("result", {})
                if last_order.get("status") in ("FILLED", "CANCELED", "REJECTED"):
                    return last_order
        except Exception as e:
            print(f"  [경고] 주문 상세 조회 실패({order_id}): {e}")
    return last_order


def confirm_order(client: TossClient, order_id: str, sym: str, side: str) -> tuple[str, dict, float]:
    """체결 확인. FILLED가 아니면 취소 시도 후 최종 체결 상태 재조회. (최초 상태, execution, 체결수량) 반환"""
    detail = fetch_order_execution(client, order_id)
    status = detail.get("status", "")
    if status != "FILLED":
        canceled = False
        if hasattr(client, "cancel_order"):
            try:
                client.cancel_order(order_id)
                canceled = True
            except Exception as e:
                print(f"  [경고] {side} 미체결 취소 실패({sym}, {order_id}): {e}")
        detail = fetch_order_execution(client, order_id, max_wait_sec=4)

    exe = detail.get("execution") or {}
    filled_qty = float(exe.get("filledQuantity") or 0.0)
    if status != "FILLED":
        warn = (
            f"[경고] {sym} {side} 주문({order_id}) 시간 초과 | "
            f"취소시도: {'성공' if canceled else '실패/미지원'} | 최종체결수량: {filled_qty}"
        )
        print(" ", warn)
        send_alert(warn)
    return status, exe, filled_qty


# ============================================================
# 3. 5분봉 데이터 & 지표 계산 (단일 + 고속 배치)
# ============================================================
def _compute_intraday_indicators(raw_df: pd.DataFrame, today_et_date) -> pd.DataFrame:
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()

    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in raw_df.columns for col in required):
        return pd.DataFrame()

    df = raw_df[required].dropna().copy()
    if len(df) < 20:
        return pd.DataFrame()

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(ET)
    else:
        df.index = df.index.tz_convert(ET)

    # ATR만 연속 데이터로 워밍업
    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(14).mean()

    today_df = df[
        (df.index.date == today_et_date)
        & (df.index.time >= dtime(9, 30))
        & (df.index.time <= dtime(16, 0))
    ].copy()

    if today_df.empty:
        return pd.DataFrame()

    # ROLL_HIGH와 ROLL_VOL은 당일 정규장 데이터로만 계산 (어제 오후 저거래량/고가 혼입 차단)
    today_df["ROLL_HIGH"] = today_df["High"].shift(1).rolling(ROLLING_BARS, min_periods=3).max()
    today_df["ROLL_VOL"] = today_df["Volume"].shift(1).rolling(ROLLING_BARS, min_periods=3).mean()

    tp = (today_df["High"] + today_df["Low"] + today_df["Close"]) / 3.0
    cum_vol = today_df["Volume"].cumsum().replace(0, np.nan)
    today_df["VWAP"] = (tp * today_df["Volume"]).cumsum() / cum_vol
    today_df["DOLLAR_VOL"] = (today_df["Close"] * today_df["Volume"]).cumsum()
    return today_df.dropna(subset=["VWAP", "ATR", "ROLL_HIGH", "ROLL_VOL"])


def fetch_intraday_batch(symbols: list[str], today_et_date) -> dict[str, pd.DataFrame]:
    """여러 종목의 5분봉을 멀티스레드 배치 다운로드로 고속 수집"""
    results: dict[str, pd.DataFrame] = {}
    if not symbols:
        return results

    sym_map = {s.replace(".", "-"): s for s in symbols}
    yf_list = list(sym_map.keys())

    try:
        raw = yf.download(
            yf_list,
            period="5d",
            interval="5m",
            group_by="ticker",
            threads=True,
            progress=False,
            auto_adjust=False,
        )
    except Exception:
        return results

    if raw is None or raw.empty:
        return results

    if not isinstance(raw.columns, pd.MultiIndex):
        # 단일 종목은 yfinance 버전에 따라 평평한 컬럼으로 올 수 있음
        if len(yf_list) == 1:
            sub = _compute_intraday_indicators(raw, today_et_date)
            if not sub.empty:
                results[sym_map[yf_list[0]]] = sub
        return results

    top_level = set(raw.columns.get_level_values(0))
    for yf_sym, orig_sym in sym_map.items():
        if yf_sym not in top_level:
            continue
        sub = _compute_intraday_indicators(raw[yf_sym], today_et_date)
        if not sub.empty:
            results[orig_sym] = sub
    return results


# ============================================================
# 4. 백그라운드 캐시 동기화 + 감시 스레드 워치독 (60초 주기)
# ============================================================
def cache_sync_worker(client: TossClient | None):
    """무거운 I/O(세션, 잔고 동기화, yfinance VWAP) + 감시 스레드 워치독"""
    while not stop_event.is_set():
        try:
            cur_et = now_et()
            cur_et_time = cur_et.time()
            if dtime(9, 25) <= cur_et_time <= dtime(16, 5):
                today_et_date = cur_et.date()
                today_et_str = today_et_date.strftime("%Y-%m-%d")

                new_session = None
                if TRADING_MODE == "live" and client is not None:
                    try:
                        new_session = client.get_us_market_session_status()
                    except Exception:
                        pass

                account_holdings = None
                if TRADING_MODE == "live" and client is not None:
                    try:
                        account_holdings = client.get_holdings()
                    except Exception:
                        pass

                with state_lock:
                    if new_session is not None:
                        runtime_cache["session"] = new_session
                    state = load_state(today_et_str)
                    if account_holdings is not None:
                        sync_live_positions_with_account(state, account_holdings)
                    pos_syms = list(state.get("positions", {}).keys())
                    regular_open = runtime_cache["session"].get("regular_open", True)
                    last_ok = float(runtime_cache["last_monitor_ok_ts"])
                    last_alert = float(runtime_cache["last_watchdog_alert_ts"])

                # 워치독: 보유 종목이 있는데 감시 스레드가 30초 이상 무응답이면 경고
                now_ts = time.time()
                if (
                    pos_syms
                    and regular_open
                    and dtime(9, 30) <= cur_et_time <= dtime(16, 0)
                    and (now_ts - last_ok) > WATCHDOG_TIMEOUT_SEC
                    and (now_ts - last_alert) > 60
                ):
                    with state_lock:
                        runtime_cache["last_watchdog_alert_ts"] = now_ts
                    warn = f"[워치독 경고] 감시 스레드가 {int(now_ts - last_ok)}초 동안 응답 없음! 보유종목({', '.join(pos_syms)}) 수동 확인 필요."
                    print(" ", warn)
                    send_alert(warn)

                if pos_syms:
                    vwap_map = fetch_intraday_batch(pos_syms, today_et_date)
                    now_ts = time.time()
                    with state_lock:
                        for sym, df in vwap_map.items():
                            if not df.empty:
                                runtime_cache["vwap_cache"][sym] = {
                                    "vwap": float(df["VWAP"].iloc[-1]),
                                    "close": float(df["Close"].iloc[-1]),
                                    "ts": now_ts,
                                }
        except Exception as e:
            print(f"  [캐시 동기화 스레드 에러] {e}")

        stop_event.wait(CACHE_REFRESH_SEC)


# ============================================================
# 5. 보유 포지션 전용 초고속 감시 스레드 (5초 주기, 병렬 매도)
# ============================================================
def _execute_live_sell_worker(
    client: TossClient,
    today_et_str: str,
    ts_kst_str: str,
    sym: str,
    pos: dict,
    price: float,
    exit_reason: str,
    fractional_open: bool,
):
    """개별 종목 LIVE 매도를 독립 스레드에서 병렬 실행 (부분체결 안전 처리)"""
    try:
        sellable_float = float(client.get_sellable_quantity(sym))
        pos_qty = float(pos["qty"])
        sell_qty = min(pos_qty, sellable_float)
        if sell_qty <= 0:
            with state_lock:
                state = load_state(today_et_str)
                if sym in state["positions"]:
                    del state["positions"][sym]
                    runtime_cache["vwap_cache"].pop(sym, None)
                    save_json(STATE_FILE, state)
            print(f"  [경고] {sym} 매도 가능 수량 없음 -> 상태 정리")
            return

        is_fractional = abs(sell_qty - round(sell_qty)) > 1e-6
        if is_fractional and not fractional_open:
            with state_lock:
                sell_cooldown_until[sym] = time.time() + SELL_RETRY_COOLDOWN_SEC
            return

        qty_param = int(round(sell_qty)) if not is_fractional else f"{sell_qty:.6f}".rstrip("0").rstrip(".")
        res = client.place_order(
            symbol=sym, side="SELL", order_type="MARKET", quantity=qty_param,
            client_order_id=make_client_order_id("dt-sell", sym),
        )
        order_status, exe, filled_qty = confirm_order(client, res["orderId"], sym, "SELL")

        if filled_qty <= 0:
            warn = f"[경고] {sym} 매도 체결수량 0 ({order_status or 'UNKNOWN'}). 포지션 유지 후 {SELL_RETRY_COOLDOWN_SEC}초 뒤 재시도."
            print(" ", warn)
            send_alert(warn)
            with state_lock:
                sell_cooldown_until[sym] = time.time() + SELL_RETRY_COOLDOWN_SEC
            return

        filled_price = float(exe.get("averageFilledPrice") or price)
        filled_amt = float(exe.get("filledAmount") or (filled_qty * filled_price))
        comm = float(exe.get("commission") or 0.0) + float(exe.get("tax") or 0.0)
        total_cost = float(pos["cost_usd"])

        sold_ratio = min(1.0, filled_qty / pos_qty) if pos_qty > 0 else 1.0
        sold_cost = total_cost * sold_ratio
        pnl_usd = (filled_amt - comm) - sold_cost
        pnl_pct = (pnl_usd / sold_cost * 100) if sold_cost > 0 else 0.0
        remaining_qty = max(0.0, pos_qty - filled_qty)

        with state_lock:
            state = load_state(today_et_str)
            state["daily_realized_pnl"] = float(state["daily_realized_pnl"]) + pnl_usd
            if remaining_qty > 1e-6 and sold_ratio < 0.99:
                if sym in state["positions"]:
                    state["positions"][sym]["qty"] = remaining_qty
                    state["positions"][sym]["cost_usd"] = max(0.0, total_cost - sold_cost)
                sell_cooldown_until[sym] = time.time() + SELL_RETRY_COOLDOWN_SEC
                partial_tag = f" (부분체결, 잔여 {remaining_qty:.6f}주)"
            else:
                state["positions"].pop(sym, None)
                runtime_cache["vwap_cache"].pop(sym, None)
                partial_tag = ""
            save_json(STATE_FILE, state)

        msg = f"[DAYTRADE LIVE SELL] {sym} {filled_qty:.6f}주 @ ${filled_price:.4f} | PnL: ${pnl_usd:+.2f} ({pnl_pct:+.2f}%) | {exit_reason}{partial_tag}"
        print(" ", msg)
        send_alert(msg)
        log_sell(ts_kst_str, sym, pos, filled_qty, filled_price, pnl_usd, pnl_pct, exit_reason, trigger_price=price)
    except Exception as e:
        print(f"  [청산 오류] {sym} 매도 실패: {e}")
        with state_lock:
            sell_cooldown_until[sym] = time.time() + SELL_RETRY_COOLDOWN_SEC
    finally:
        with state_lock:
            pending_sell_syms.discard(sym)


def monitor_positions(client: TossClient | None, verbose: bool = False):
    cur_et = now_et()
    cur_et_time = cur_et.time()
    today_et_str = cur_et.date().strftime("%Y-%m-%d")
    _, force_close_time = get_session_cutoffs(today_et_str)
    now_ts = time.time()

    with state_lock:
        session = dict(runtime_cache["session"])
        fractional_open = session.get("fractional_open", True)
        market_open = (
            dtime(9, 30) <= cur_et_time <= dtime(16, 0)
            and (TRADING_MODE != "live" or session.get("regular_open", True))
        )
        positions = (load_state(today_et_str).get("positions") or {}) if market_open else {}
        main_symbols = get_main_bot_symbols() if positions else set()
        target_syms = [
            s for s in positions.keys()
            if s not in IGNORE_SYMBOLS
            and s not in main_symbols
            and s not in pending_sell_syms
            and now_ts >= sell_cooldown_until.get(s, 0.0)
        ]
        if not target_syms:
            runtime_cache["last_monitor_ok_ts"] = time.time()
            return

    live_prices = {}
    if TRADING_MODE == "live" and client is not None:
        try:
            live_prices = client.get_prices(target_syms) or {}
        except Exception as e:
            if verbose:
                print(f"  [경고] 보유종목 실시간 시세 조회 실패: {e}")

    ts_kst_str = kst_stamp()
    force_close = cur_et_time >= force_close_time
    live_sell_orders = []

    with state_lock:
        state = load_state(today_et_str)
        changed = False

        for sym in target_syms:
            pos = state["positions"].get(sym)
            if not pos or sym in pending_sell_syms:
                continue

            cached = runtime_cache["vwap_cache"].get(sym)
            vwap = float(cached["vwap"]) if cached else float(pos["stop_price"])
            fallback_price = float(cached["close"]) if cached else float(pos["entry_price"])
            price = float(live_prices[sym]) if (sym in live_prices and float(live_prices[sym]) > 0) else fallback_price

            runtime_cache["latest_prices"][sym] = price
            entry_price = float(pos["entry_price"])
            high_price = max(float(pos.get("high_price", entry_price)), price)
            if high_price != pos.get("high_price"):
                pos["high_price"] = high_price
                changed = True

            if not pos.get("trailing_active", False) and price >= entry_price * (1.0 + TRAILING_ACTIVATE_PCT):
                pos["trailing_active"] = True
                changed = True
                print(f"  [트레일링 활성화] {sym} +{TRAILING_ACTIVATE_PCT*100:.1f}% 도달 -> 본절(+0.3%)/VWAP/고점대비 방어 시작")

            if pos.get("trailing_active", False):
                breakeven_stop = entry_price * (1.0 + TRAILING_FEE_BUFFER)
                peak_pullback_stop = high_price * (1.0 - TRAILING_PULLBACK_PCT)
                effective_stop = max(float(pos["stop_price"]), breakeven_stop, vwap, peak_pullback_stop)
            else:
                effective_stop = float(pos["stop_price"])

            exit_reason = None
            if force_close:
                exit_reason = "EOD_FORCE_CLOSE"
            elif price <= effective_stop:
                exit_reason = "TRAILING_STOP_VWAP" if pos.get("trailing_active", False) else "STOP_LOSS"
            elif price >= float(pos["target_price"]):
                exit_reason = "TAKE_PROFIT"

            if not exit_reason:
                if verbose:
                    unreal_pct = (price / entry_price - 1.0) * 100
                    print(
                        f"  [HOLD] {sym} @ ${price:.4f} ({unreal_pct:+.2f}%) | "
                        f"Stop: ${effective_stop:.4f} | Target: ${float(pos['target_price']):.4f}"
                    )
                continue

            if TRADING_MODE == "paper":
                gross = float(pos["qty"]) * price
                comm = gross * PAPER_COMMISSION_RATE
                proceeds = gross - comm
                pnl_usd = proceeds - float(pos["cost_usd"])
                pnl_pct = (pnl_usd / float(pos["cost_usd"]) * 100) if float(pos["cost_usd"]) > 0 else 0.0

                state["cash"] = float(state["cash"]) + proceeds
                state["daily_realized_pnl"] = float(state["daily_realized_pnl"]) + pnl_usd
                del state["positions"][sym]
                runtime_cache["vwap_cache"].pop(sym, None)
                changed = True

                msg = f"[DAYTRADE PAPER SELL] {sym} @ ${price:.4f} | PnL: ${pnl_usd:+.2f} ({pnl_pct:+.2f}%) | {exit_reason}"
                print(" ", msg)
                send_alert(msg)
                log_sell(ts_kst_str, sym, pos, float(pos["qty"]), price, pnl_usd, pnl_pct, exit_reason, trigger_price=price)
            else:
                pending_sell_syms.add(sym)
                live_sell_orders.append((sym, dict(pos), price, exit_reason))

        if changed:
            save_json(STATE_FILE, state)
        runtime_cache["last_monitor_ok_ts"] = time.time()

    if TRADING_MODE == "live" and client is not None:
        for sym, pos, price, exit_reason in live_sell_orders:
            threading.Thread(
                target=_execute_live_sell_worker,
                args=(client, today_et_str, ts_kst_str, sym, pos, price, exit_reason, fractional_open),
                daemon=True,
            ).start()


def position_monitor_worker(client: TossClient | None):
    """5초마다 실시간 가격만 확인해 손절·익절 집행"""
    while not stop_event.is_set():
        try:
            monitor_positions(client, verbose=False)
        except Exception as e:
            print(f"  [감시 스레드 에러] {e}")
        stop_event.wait(POSITION_CHECK_SEC)


# ============================================================
# 6. 전체 워치리스트 스캔 & 신규 매수 (CHECK_INTERVAL_SEC 주기)
# ============================================================
def _empty_risk(note: str) -> dict:
    return {
        "active": False, "level": "none", "budget_mult": 1.0,
        "windows": [], "blocked": {}, "summary": "", "note": note,
    }


def _parse_hhmm(text: str) -> dtime | None:
    try:
        hh, mm = str(text).strip().split(":")[:2]
        return dtime(int(hh), int(mm))
    except Exception:
        return None


def _risk_notice(msg: str, alert: bool = True):
    """같은 안내는 한 번만 출력/알림"""
    if runtime_cache["risk_flags_notice"] == msg:
        return
    runtime_cache["risk_flags_notice"] = msg
    print(f"  {msg}")
    if alert:
        send_alert(msg)


def load_risk_flags(today_et_str: str) -> dict:
    """risk_flags.json을 읽어 안전한 범위로 정규화. 파일이 없거나, 날짜가 오늘(ET)이 아니거나, 깨져 있으면 무시하고 평소대로 매매."""
    if not os.path.exists(RISK_FLAGS_FILE):
        _risk_notice("[위험신호] risk_flags.json 없음 -> 평소대로 매매", alert=False)
        return _empty_risk("파일 없음")

    try:
        mtime = os.path.getmtime(RISK_FLAGS_FILE)
    except OSError:
        return _empty_risk("파일 접근 실패")

    cache_key = (mtime, today_et_str)
    if runtime_cache["risk_flags_key"] == cache_key and runtime_cache["risk_flags"] is not None:
        return runtime_cache["risk_flags"]

    try:
        with open(RISK_FLAGS_FILE, "r", encoding="utf-8-sig") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            raise ValueError("JSON 최상위가 객체가 아님")
    except Exception as e:
        _risk_notice(f"[위험신호] risk_flags.json 읽기 실패({e}) -> 무시하고 평소대로 매매")
        risk = _empty_risk("읽기 실패")
        runtime_cache["risk_flags"], runtime_cache["risk_flags_key"] = risk, cache_key
        return risk

    file_date = str(raw.get("date_et", "")).strip()
    if file_date != today_et_str:
        _risk_notice(f"[위험신호] risk_flags.json 날짜({file_date or '없음'})가 오늘({today_et_str})과 달라 무시합니다", alert=False)
        risk = _empty_risk("날짜 불일치")
        runtime_cache["risk_flags"], runtime_cache["risk_flags_key"] = risk, cache_key
        return risk

    level = str(raw.get("risk_level", "normal")).strip().lower()
    if level not in ("normal", "elevated", "high"):
        level = "normal"

    try:
        mult = float(raw.get("budget_multiplier", 1.0))
    except (TypeError, ValueError):
        mult = 1.0
    mult = min(1.0, max(RISK_MIN_BUDGET_MULT, mult))

    windows = []
    for w in (raw.get("no_entry_windows_et") or [])[:RISK_MAX_WINDOWS]:
        if not isinstance(w, dict):
            continue
        start, end = _parse_hhmm(w.get("start")), _parse_hhmm(w.get("end"))
        if start is None or end is None or end <= start:
            continue
        start_min = start.hour * 60 + start.minute
        end_min = min(end.hour * 60 + end.minute, start_min + RISK_MAX_WINDOW_MIN)
        end = dtime(end_min // 60, end_min % 60)
        windows.append((start, end, str(w.get("reason", ""))[:80]))

    blocked = {}
    raw_blocked = raw.get("blocked_symbols") or {}
    if isinstance(raw_blocked, list):
        raw_blocked = {s: "" for s in raw_blocked}
    if isinstance(raw_blocked, dict):
        for sym, reason in list(raw_blocked.items())[:RISK_MAX_BLOCKED]:
            sym_u = str(sym).strip().upper()
            if sym_u and len(sym_u) <= 10 and all(ch.isalnum() or ch in ".-" for ch in sym_u):
                blocked[sym_u] = str(reason or "")[:80]

    risk = {
        "active": True, "level": level, "budget_mult": mult,
        "windows": windows, "blocked": blocked,
        "summary": str(raw.get("summary", ""))[:300], "note": "적용",
    }
    runtime_cache["risk_flags"], runtime_cache["risk_flags_key"] = risk, cache_key

    win_txt = ", ".join(f"{a.strftime('%H:%M')}~{b.strftime('%H:%M')}({r})" for a, b, r in windows) or "없음"
    blk_txt = ", ".join(sorted(blocked)) or "없음"
    _risk_notice(
        f"[위험신호 적용 | {today_et_str}] 등급: {level} | 예산 x{mult:.2f} | "
        f"진입금지 시간(ET): {win_txt} | 진입금지 종목: {blk_txt}"
        + (f"\n- 요약: {risk['summary']}" if risk["summary"] else "")
    )
    return risk


def risk_tags_text(risk: dict) -> str:
    if not risk.get("active"):
        return ""
    tags = []
    if risk["budget_mult"] < 1.0:
        tags.append(f"budget_x{risk['budget_mult']:.2f}")
    if risk["windows"]:
        tags.append("windows:" + "|".join(r or "event" for _, _, r in risk["windows"]))
    return ";".join(tags)


def run_full_scan(client: TossClient | None):
    cur_et = now_et()
    ts_kst_str = kst_stamp()
    today_et_date = cur_et.date()
    today_et_str = today_et_date.strftime("%Y-%m-%d")
    cur_et_time = cur_et.time()
    no_new_entry_time, force_close_time = get_session_cutoffs(today_et_str)

    early_tag = " [조기마감일 13:00 ET]" if today_et_str in EARLY_CLOSE_DATES else ""
    print(f"\n[{ts_kst_str} KST | {TRADING_MODE.upper()}] 데이트레이드(비율 {DAYTRADE_BUDGET_RATIO*100:.0f}% 자동반영){early_tag} 전체 스캔 시작")

    if cur_et_time < dtime(9, 35) or cur_et_time > dtime(16, 0):
        print("  -> 미국 정규장 시간이 아닙니다. 대기합니다.")
        return

    risk = load_risk_flags(today_et_str)
    risk_mult = risk["budget_mult"]
    log_daily_regime(today_et_str)

    account_holdings = {}
    live_buying_power = None
    if TRADING_MODE == "live" and client is not None:
        try:
            session = client.get_us_market_session_status()
            with state_lock:
                runtime_cache["session"] = session
        except Exception:
            session = dict(runtime_cache["session"])
        if not session.get("regular_open", True):
            print("  -> 토스 기준 정규장 마감 상태. 대기합니다.")
            return
        fractional_open = session.get("fractional_open", True)
        account_holdings = client.get_holdings()
        live_buying_power = float(client.get_buying_power("USD"))
    else:
        fractional_open = True

    refresh_dynamic_watchlist(client)

    with state_lock:
        state = load_state(today_et_str)
        if TRADING_MODE == "live":
            sync_live_positions_with_account(state, account_holdings)

        main_symbols = get_main_bot_symbols()
        held_syms = set(_extract_held_details(account_holdings)) if TRADING_MODE == "live" else set(state["positions"])
        external_account_syms = {
            s.upper() for s in held_syms
            if s.upper() not in state["positions"]
        }
        protected_symbols = IGNORE_SYMBOLS | main_symbols | external_account_syms
        active_pos_syms = [
            sym for sym in state["positions"].keys()
            if sym not in IGNORE_SYMBOLS and sym not in main_symbols
            and (TRADING_MODE != "live" or sym.upper() in held_syms)
        ]

    if TRADING_MODE == "live" and client is not None and active_pos_syms:
        try:
            fresh_prices = client.get_prices(active_pos_syms) or {}
            with state_lock:
                for s, px in fresh_prices.items():
                    if float(px) > 0:
                        runtime_cache["latest_prices"][s] = float(px)
        except Exception as e:
            print(f"  [경고] 보유종목 현재가 갱신 실패: {e}")

    with state_lock:
        state = load_state(today_et_str)
        for sym in active_pos_syms:
            pos = state["positions"].get(sym)
            if not pos:
                continue
            p = runtime_cache["latest_prices"].get(sym, float(pos["entry_price"]))
            unreal_pct = (p / float(pos["entry_price"]) - 1.0) * 100
            trail_tag = " [TRAIL ON]" if pos.get("trailing_active", False) else ""
            print(f"  [HOLD] {sym} @ ${p:.4f} ({unreal_pct:+.2f}%) | Stop: ${float(pos['stop_price']):.4f} | Target: ${float(pos['target_price']):.4f}{trail_tag}")

        buying_power = live_buying_power if (TRADING_MODE == "live" and live_buying_power is not None) else float(state["cash"])
        dynamic_budget, available_cash, daily_pnl_pct = calc_budget(state, buying_power, risk_mult)
        print(
            f"  동적예산({DAYTRADE_BUDGET_RATIO*100:.0f}%): ${dynamic_budget:.2f} (1회 ${dynamic_budget/MAX_POSITIONS:.2f} | 가용 ${available_cash:.2f}) | "
            f"슬롯: {len(state['positions'])}/{MAX_POSITIONS} | 금일매매: {state['trades_count_today']}/{MAX_TRADES_PER_DAY} | 일일손익률: {daily_pnl_pct*100:+.2f}%"
        )
        save_json(STATE_FILE, state)

        if cur_et_time >= force_close_time or cur_et_time >= no_new_entry_time:
            stop_msg = f"{no_new_entry_time.strftime('%H:%M')} ET 이후 신규 진입 중단 구간입니다."
        elif daily_pnl_pct <= DAILY_LOSS_LIMIT:
            stop_msg = f"일일 손실 한도({DAILY_LOSS_LIMIT*100:.1f}%) 도달. 당일 매수 중단."
        elif len(state["positions"]) >= MAX_POSITIONS or state["trades_count_today"] >= MAX_TRADES_PER_DAY:
            stop_msg = "슬롯 또는 일일 매매 횟수 상한 도달."
        else:
            stop_msg = None
        if stop_msg:
            print(f"  -> {stop_msg}")
            return

        scan_targets = [
            sym for sym in runtime_cache["watchlist"]
            if sym not in protected_symbols and sym not in state["positions"] and sym not in state["traded_today"]
        ]

    for start, end, reason in risk["windows"]:
        if start <= cur_et_time < end:
            window_txt = f"{start.strftime('%H:%M')}~{end.strftime('%H:%M')} ET {reason}".strip()
            print(f"  -> [위험신호] 신규 진입 금지 시간대({window_txt}). 보유 종목 감시는 계속합니다.")
            return

    if risk["blocked"]:
        skipped = [s for s in scan_targets if s in risk["blocked"]]
        if skipped:
            print(f"  -> [위험신호] 진입 금지 종목 제외: {', '.join(skipped)}")
        scan_targets = [s for s in scan_targets if s not in risk["blocked"]]

    scan_targets = filter_excluded_securities(client, scan_targets)

    batch_symbols = list(dict.fromkeys(["QQQ"] + scan_targets))
    intraday_map = fetch_intraday_batch(batch_symbols, today_et_date)
    archive_intraday_bars(intraday_map, today_et_str)

    market_bullish = False
    qqq_gap_pct = ""
    qqq_df = intraday_map.get("QQQ", pd.DataFrame())
    if qqq_df.empty or len(qqq_df) < 2:
        print("  -> [시장필터] QQQ 조회 실패 -> 약세장 기준 적용")
    else:
        qqq_last = qqq_df.iloc[-2]
        qqq_price = float(qqq_last["Close"])
        qqq_vwap = float(qqq_last["VWAP"])
        qqq_gap_pct = round((qqq_price / qqq_vwap - 1.0) * 100, 3)
        market_bullish = qqq_price > qqq_vwap
        if market_bullish:
            print(f"  -> [시장필터 통과] QQQ(${qqq_price:.2f}) > VWAP(${qqq_vwap:.2f}) -> 전체 종목 스캔")
        elif BEAR_MARKET_EXCEPTION:
            print(
                f"  -> [시장필터 부분차단] QQQ(${qqq_price:.2f}) <= VWAP(${qqq_vwap:.2f}) "
                f"-> 일반주 차단, 페니스탁(~${PENNY_STOCK_MAX_PRICE:.0f}) 또는 급등주(>+{SURGE_EXCEPTION_RET*100:.0f}%)만 예외 허용"
            )
            log_signal(ts_kst_str, "QQQ", qqq_price, qqq_vwap, 0.0, "PARTIAL_BLOCK_EXCEPT_PENNY_SURGE")
        else:
            print(f"  -> [시장필터 차단] QQQ(${qqq_price:.2f}) <= VWAP(${qqq_vwap:.2f}) -> 신규 진입 없음 (v2: 약세장 예외 비활성)")
            log_signal(ts_kst_str, "QQQ", qqq_price, qqq_vwap, 0.0, "MARKET_BLOCK_V2")
            return

    scan_now_et = now_et()
    candidates = []
    for sym in scan_targets:
        df = intraday_map.get(sym)
        if df is None or df.empty or len(df) < 4:
            continue

        last = df.iloc[-2]
        bar_age_sec = (scan_now_et - last.name).total_seconds()
        if bar_age_sec > MAX_BAR_AGE_SEC:
            continue

        today_open = float(df["Open"].iloc[0])
        price = float(last["Close"])
        vwap = float(last["VWAP"])
        atr = float(last["ATR"])
        roll_high = float(last["ROLL_HIGH"])
        roll_vol = float(last["ROLL_VOL"])
        cur_vol = float(last["Volume"])
        dollar_vol = float(last["DOLLAR_VOL"])

        if price < MIN_PRICE or dollar_vol < MIN_DOLLAR_VOL or today_open <= 0 or atr <= 0 or vwap <= 0:
            continue

        if (atr / price) > MAX_ATR_PCT:
            continue
        if (price / vwap - 1.0) > MAX_VWAP_EXT_PCT:
            continue

        intraday_ret = (price / today_open) - 1.0

        if not market_bullish:
            if not BEAR_MARKET_EXCEPTION:
                continue
            is_penny = price < PENNY_STOCK_MAX_PRICE
            is_surge = intraday_ret >= SURGE_EXCEPTION_RET
            if not (is_penny or is_surge):
                continue

        if (
            price > vwap
            and intraday_ret >= MIN_INTRADAY_RET
            and price > roll_high
            and cur_vol >= roll_vol * VOL_MULT
        ):
            candidates.append({
                "symbol": sym, "price": price, "vwap": vwap, "atr": atr,
                "intraday_ret": intraday_ret, "dollar_vol": dollar_vol,
                "vol_ratio": cur_vol / roll_vol if roll_vol > 0 else 0,
                "bear_exception": not market_bullish,
            })

    candidates.sort(key=lambda x: x["dollar_vol"] * max(0.01, x["intraday_ret"]), reverse=True)
    if not candidates:
        print("  -> 조건 충족 종목 없음.")
        return

    for c in candidates:
        sym = c["symbol"]
        entry_price = c["price"]
        vwap = c["vwap"]
        atr = c["atr"]

        cur_buying_power = None
        if TRADING_MODE == "live" and client is not None:
            try:
                px_map = client.get_prices([sym]) or {}
                live_px = float(px_map.get(sym, 0.0))
                if live_px > 0:
                    if live_px <= vwap:
                        print(f"  [진입 취소] {sym} 실시간가(${live_px:.4f}) <= VWAP(${vwap:.4f}) 이탈")
                        continue
                    if (live_px / entry_price - 1.0) > MAX_CHASE_PCT:
                        print(f"  [진입 취소] {sym} 실시간가(${live_px:.4f}) 신호가 대비 +{MAX_CHASE_PCT*100:.1f}% 초과 급등")
                        continue
                    entry_price = live_px
                cur_buying_power = float(client.get_buying_power("USD"))
            except Exception as e:
                print(f"  [경고] {sym} 매수 전 실시간 검증 실패: {e}")
                continue

        with state_lock:
            state = load_state(today_et_str)
            if len(state["positions"]) >= MAX_POSITIONS or state["trades_count_today"] >= MAX_TRADES_PER_DAY:
                break
            if sym in state["positions"] or sym in state["traded_today"]:
                continue

            buying_power = cur_buying_power if (TRADING_MODE == "live" and cur_buying_power is not None) else float(state["cash"])
            dynamic_budget, available_cash, daily_pnl_pct = calc_budget(state, buying_power, risk_mult)
            if daily_pnl_pct <= DAILY_LOSS_LIMIT:
                print(f"  -> 스캔 중 일일 손실 한도({DAILY_LOSS_LIMIT*100:.1f}%) 도달. 매수 취소.")
                break

            stop_price, target_price = calc_stop_and_target(entry_price, vwap, atr)
            if entry_price - stop_price <= 0:
                continue

            alloc_usd = min(available_cash, dynamic_budget / MAX_POSITIONS)
            if alloc_usd < MIN_ORDER_USD:
                continue

            tag = "BEAR_EXCEPTION" if c["bear_exception"] else "BULL_MARKET"
            pos = None

            if TRADING_MODE == "paper":
                cost_usd = alloc_usd * (1.0 + PAPER_COMMISSION_RATE)
                if cost_usd > state["cash"]:
                    continue
                state["cash"] = float(state["cash"]) - cost_usd
                pos = new_position(alloc_usd / entry_price, entry_price, cost_usd, stop_price, target_price, ts_kst_str)
                record_buy(state, sym, pos, vwap)
                fill_txt = f"${alloc_usd:.2f} @ ${entry_price:.4f} (+{c['intraday_ret']*100:.1f}%, Vol {c['vol_ratio']:.1f}x)"

        if TRADING_MODE == "live" and client is not None:
            if not fractional_open:
                print(f"  [매수 보류] {sym}: 소수점 금액 주문 불가 시간대")
                continue

            try:
                try:
                    res = client.place_order(
                        symbol=sym, side="BUY", order_type="MARKET", order_amount=round(alloc_usd, 2),
                        client_order_id=make_client_order_id("dt-buy", sym),
                    )
                except Exception as e:
                    err_str = str(e)
                    int_qty = int(alloc_usd // entry_price) if entry_price > 0 else 0
                    if ("stock-restricted" in err_str or "소수점" in err_str or "422" in err_str) and int_qty >= 1:
                        print(f"  [소수점 제한 -> 정수 전환] {sym} {int_qty}주 시장가 재시도")
                        res = client.place_order(
                            symbol=sym, side="BUY", order_type="MARKET", quantity=int_qty,
                            client_order_id=make_client_order_id("dt-buy-int", sym),
                        )
                    else:
                        raise

                _, exe, filled_qty = confirm_order(client, res["orderId"], sym, "BUY")
                if filled_qty > 0:
                    filled_price = float(exe.get("averageFilledPrice") or entry_price)
                    filled_amt = float(exe.get("filledAmount") or (filled_qty * filled_price))
                    comm = float(exe.get("commission") or 0.0) + float(exe.get("tax") or 0.0)
                    final_stop, final_target = calc_stop_and_target(filled_price, vwap, atr)
                    pos = new_position(filled_qty, filled_price, filled_amt + comm, final_stop, final_target, ts_kst_str)
                    fill_txt = f"${filled_amt:.2f} ({filled_qty:.6f}주 @ ${filled_price:.4f})"
            except Exception as e:
                print(f"  [매수 스킵] {sym} 주문 실패: {e}")

            # 체결 실패/주문 오류 종목도 오늘 재시도하지 않도록 traded_today에 기록
            with state_lock:
                state = load_state(today_et_str)
                if pos is not None:
                    record_buy(state, sym, pos, vwap)
                else:
                    if sym not in state["traded_today"]:
                        state["traded_today"].append(sym)
                    save_json(STATE_FILE, state)

        if pos is None:
            continue

        msg = (
            f"[DAYTRADE {TRADING_MODE.upper()} BUY | {tag}] {sym} {fill_txt} | "
            f"Stop: ${pos['stop_price']:.4f} | Target: ${pos['target_price']:.4f}"
        )
        print(" ", msg)
        send_alert(msg)
        log_signal(ts_kst_str, sym, pos["entry_price"], vwap, c["intraday_ret"], f"BUY_EXECUTED_{tag}")
        log_trade({
            "timestamp_kst": ts_kst_str, "mode": TRADING_MODE, "symbol": sym, "side": "BUY",
            "qty": round(pos["qty"], 6), "entry_price": round(pos["entry_price"], 4),
            "exit_price": "", "pnl_usd": "", "pnl_pct": "",
            "reason": f"{tag}_VWAP_BREAKOUT (Vol {c['vol_ratio']:.1f}x)",
            "stop_price": round(pos["stop_price"], 4), "target_price": round(pos["target_price"], 4),
            "high_price": round(pos["entry_price"], 4), "trailing_active": False,
            "risk_level": risk["level"], "risk_tags": risk_tags_text(risk),
            "signal_price": round(c["price"], 4),
            "slippage_pct": slippage_pct("BUY", c["price"], pos["entry_price"]),
            "market_bullish": market_bullish, "qqq_vwap_gap_pct": qqq_gap_pct,
        })


if __name__ == "__main__":
    try:
        toss_client = TossClient()
    except Exception as e:
        print(f"[경고] TossClient 초기화 실패(백업 리스트 사용): {e}")
        toss_client = None

    start_msg = (
        f"[데이트레이드 봇 {STRATEGY_VERSION} (예산 {DAYTRADE_BUDGET_RATIO*100:.0f}% / 고아복구·워치독·당일지표 반영) 시작 | {TRADING_MODE.upper()}]\n"
        f"- v2 설정: 하루 {MAX_TRADES_PER_DAY}회, 거래량 {VOL_MULT:.1f}배, 약세장 예외 {'ON' if BEAR_MARKET_EXCEPTION else 'OFF'}, ETF 제외 {'ON' if EXCLUDE_ETF else 'OFF'}\n"
        f"- 분석 기록: {TRADES_CSV}(슬리피지·장세), {REGIME_CSV}, {BARS_ARCHIVE_DIR}/\n"
        f"- 전체 스캔: {CHECK_INTERVAL_SEC}초(당일완성봉+12분신선도+실시간재검증) / 감시: {POSITION_CHECK_SEC}초 / 동기화: {CACHE_REFRESH_SEC}초\n"
        f"- 진입 필터: 주가 >= ${MIN_PRICE:.2f}, 거래대금 >= ${MIN_DOLLAR_VOL/1e6:.0f}M, ATR <= {MAX_ATR_PCT*100:.0f}%, VWAP이격 <= {MAX_VWAP_EXT_PCT*100:.0f}%\n"
        f"- 손절 상한: -{MAX_STOP_PCT*100:.1f}% / 최소 익절: +{MIN_TARGET_PCT*100:.1f}% / 트레일링: +{TRAILING_ACTIVATE_PCT*100:.1f}%(고점-{TRAILING_PULLBACK_PCT*100:.1f}%)\n"
        f"- 보호 제외(IGNORE): {', '.join(sorted(IGNORE_SYMBOLS)) or '없음'}\n"
        f"- 뉴스 위험신호: {RISK_FLAGS_FILE} (오늘 날짜 파일만 적용, 진입 축소 방향으로만 작동)"
    )
    print(start_msg)
    send_alert(start_msg)

    workers = [
        threading.Thread(target=fn, args=(toss_client,), daemon=True)
        for fn in (cache_sync_worker, position_monitor_worker)
    ]
    for t in workers:
        t.start()

    try:
        while True:
            try:
                run_full_scan(toss_client)
            except Exception as e:
                print(f"  [스캔 에러] {e}")
            stop_event.wait(CHECK_INTERVAL_SEC)
    except KeyboardInterrupt:
        print("\n[종료] 사용자 요청으로 봇을 안전하게 종료합니다.")
        stop_event.set()
        for t in workers:
            t.join(timeout=5)

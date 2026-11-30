import hashlib
import json
import math
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone
import requests
from dotenv import load_dotenv

load_dotenv()

TOKEN_CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".toss_token_cache.json")


def format_us_price(price: float) -> str:
    """미국주식 호가 단위 ($1 이상: 소수 둘째 자리, $1 미만: 넷째 자리)"""
    if price < 1.0:
        return f"{max(price, 0.0001):.4f}"
    return f"{price:.2f}"


def format_us_quantity(qty: float) -> str:
    """소수점 수량 최대 6자리 내림 절삭 (초과 매도 방지)"""
    floored = math.floor(qty * 1_000_000) / 1_000_000
    text = f"{floored:.6f}".rstrip("0").rstrip(".")
    return text if text else "0"


def make_client_order_id(prefix: str, symbol: str) -> str:
    """토스 API clientOrderId 규칙 (최대 36자, 영숫자/-/_ 만 허용)"""
    safe_sym = re.sub(r"[^a-zA-Z0-9\-_]", "-", symbol)
    return f"{prefix}-{safe_sym}-{int(time.time())}"[:36]


class TossClient:
    def __init__(self):
        self.base_url = os.getenv("TOSS_BASE_URL", "https://openapi.tossinvest.com").rstrip("/")
        self.client_id = os.getenv("TOSS_CLIENT_ID")
        self.client_secret = os.getenv("TOSS_CLIENT_SECRET")
        self.access_token = None
        self.token_expires_at = 0
        self.account_seq = None
        # 여러 스레드가 동시에 토큰을 발급받지 않도록 잠금 + 실패 시 재요청 금지 시간
        self._token_lock = threading.Lock()
        self._token_blocked_until = 0.0
        self._token_fail_count = 0
        self._load_cached_token()

    # ---- 토큰 파일 캐시: 재시작해도 유효한 토큰을 재사용해 발급 횟수를 줄임 ----
    def _token_cache_key(self) -> str:
        return hashlib.sha256(f"{self.base_url}|{self.client_id}".encode()).hexdigest()[:16]

    def _load_cached_token(self) -> None:
        try:
            with open(TOKEN_CACHE_FILE, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("key") == self._token_cache_key() and time.time() < cached.get("expires_at", 0) - 60:
                self.access_token = cached["access_token"]
                self.token_expires_at = cached["expires_at"]
        except Exception:
            pass

    def _save_cached_token(self) -> None:
        try:
            tmp = TOKEN_CACHE_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({
                    "key": self._token_cache_key(),
                    "access_token": self.access_token,
                    "expires_at": self.token_expires_at,
                }, f)
            os.replace(tmp, TOKEN_CACHE_FILE)
        except Exception:
            pass

    def _invalidate_token(self, used_token: str | None) -> None:
        with self._token_lock:
            # 다른 스레드가 이미 새 토큰으로 바꿨다면 그대로 둠
            if used_token is None or self.access_token == used_token:
                self.access_token = None
                self.token_expires_at = 0

    def get_access_token(self) -> str:
        if self.access_token and time.time() < self.token_expires_at - 60:
            return self.access_token

        with self._token_lock:
            # 잠금 대기 중 다른 스레드가 이미 발급받았으면 재사용
            if self.access_token and time.time() < self.token_expires_at - 60:
                return self.access_token

            remaining = self._token_blocked_until - time.time()
            if remaining > 0:
                raise RuntimeError(f"토큰 발급 대기 중 (한도/인증 오류 후 {remaining:.0f}초 남음)")

            url = f"{self.base_url}/oauth2/token"
            payload = {
                "grant_type": "client_credentials",
                "client_id": self.client_id,
                "client_secret": self.client_secret,
            }
            res = requests.post(url, data=payload, timeout=10)
            if not res.ok:
                self._token_fail_count += 1
                if res.status_code == 429:
                    try:
                        retry_after = float(res.headers.get("Retry-After", 0))
                    except ValueError:
                        retry_after = 0
                    # 30초부터 시작해 연속 실패 시 최대 5분까지 늘림
                    wait = max(retry_after, min(30 * (2 ** (self._token_fail_count - 1)), 300))
                else:
                    # 401 등 인증 오류는 반복 요청해도 소용없으므로 5분 대기
                    wait = 300
                self._token_blocked_until = time.time() + wait
                raise RuntimeError(f"토큰 발급 실패 ({res.status_code}, {wait:.0f}초 후 재시도): {res.text}")

            data = res.json()
            self.access_token = data["access_token"]
            self.token_expires_at = time.time() + int(data.get("expires_in", 86400))
            self._token_fail_count = 0
            self._token_blocked_until = 0.0
            self._save_cached_token()
            return self.access_token

    def _headers(self, include_account: bool = False) -> dict:
        headers = {
            "Authorization": f"Bearer {self.get_access_token()}",
            "Content-Type": "application/json",
        }
        if include_account:
            headers["X-Tossinvest-Account"] = str(self.get_account_seq())
        return headers

    def _request(self, method: str, url: str, include_account: bool = False, **kwargs) -> requests.Response:
        for attempt in range(4):
            headers = self._headers(include_account=include_account)
            res = requests.request(
                method,
                url,
                headers=headers,
                timeout=10,
                **kwargs,
            )
            if res.status_code == 429 and attempt < 3:
                wait_sec = float(res.headers.get("Retry-After", 1)) + 0.5
                time.sleep(wait_sec)
                continue
            if res.status_code == 401 and attempt < 1:
                # 토큰 만료 등: 한 번만 재발급 후 재시도 (반복 재발급으로 한도 소진 방지)
                self._invalidate_token(headers["Authorization"].removeprefix("Bearer "))
                continue
            return res
        return res

    def get_account_seq(self) -> int:
        if self.account_seq is not None:
            return self.account_seq

        url = f"{self.base_url}/api/v1/accounts"
        res = self._request("GET", url, include_account=False)
        if not res.ok:
            raise RuntimeError(f"계좌 목록 조회 실패 ({res.status_code}): {res.text}")

        accounts = res.json().get("result", [])
        if not accounts:
            raise RuntimeError("조회 가능한 종합매매 계좌가 없습니다.")

        self.account_seq = accounts[0]["accountSeq"]
        return self.account_seq

    def get_rankings(
        self,
        market_country: str = "US",
        ranking_type: str = "TOSS_SECURITIES_TRADING_AMOUNT",
        duration: str = "1d",
        count: int = 100,
        exclude_caution: bool = True,
    ) -> dict:
        url = f"{self.base_url}/api/v1/rankings"
        params = {
            "type": ranking_type,
            "marketCountry": market_country,
            "duration": duration,
            "excludeInvestmentCaution": str(exclude_caution).lower(),
            "count": min(count, 100),
        }
        res = self._request("GET", url, params=params)
        if not res.ok:
            raise RuntimeError(f"랭킹 조회 실패 ({res.status_code}): {res.text}")

        return res.json()["result"]

    def get_stocks_info(self, symbols: list[str]) -> dict[str, dict]:
        if not symbols:
            return {}

        info_map = {}
        for i in range(0, len(symbols), 200):
            chunk = symbols[i : i + 200]
            url = f"{self.base_url}/api/v1/stocks"
            res = self._request("GET", url, params={"symbols": ",".join(chunk)})
            if not res.ok:
                raise RuntimeError(f"종목 정보 조회 실패 ({res.status_code}): {res.text}")

            for item in res.json().get("result", []):
                info_map[item["symbol"]] = item
        return info_map

    def get_prices(self, symbols: list[str]) -> dict[str, float]:
        if not symbols:
            return {}

        prices = {}
        for i in range(0, len(symbols), 200):
            chunk = symbols[i : i + 200]
            url = f"{self.base_url}/api/v1/prices"
            res = self._request("GET", url, params={"symbols": ",".join(chunk)})
            if not res.ok:
                raise RuntimeError(f"현재가 조회 실패 ({res.status_code}): {res.text}")

            for item in res.json().get("result", []):
                prices[item["symbol"]] = float(item["lastPrice"])
        return prices

    def get_daily_candles(self, symbol: str, count: int = 150) -> list[dict]:
        url = f"{self.base_url}/api/v1/candles"
        res = self._request(
            "GET",
            url,
            params={
                "symbol": symbol,
                "interval": "1d",
                "count": min(count, 200),
                "adjusted": "true",
            },
        )
        if not res.ok:
            raise RuntimeError(f"캔들 조회 실패 [{symbol}] ({res.status_code}): {res.text}")

        raw = res.json()["result"]["candles"]
        return [
            {
                "timestamp": c["timestamp"],
                "open": float(c["openPrice"]),
                "high": float(c["highPrice"]),
                "low": float(c["lowPrice"]),
                "close": float(c["closePrice"]),
                "volume": float(c["volume"]),
            }
            for c in reversed(raw)
        ]

    def get_us_market_session_status(self) -> dict:
        """
        미국 정규장 개장 여부 및 소수점 주문 가능 시간(정규장 종료 1시간 전까지) 체크
        - 안전 마진으로 정규장 종료 62분 전까지를 fractional_open=True로 판정
        """
        url = f"{self.base_url}/api/v1/market-calendar/US"
        res = self._request("GET", url)
        if not res.ok:
            raise RuntimeError(f"미국 장 캘린더 조회 실패 ({res.status_code}): {res.text}")

        result = res.json()["result"]
        now = datetime.now(timezone.utc)

        for day_key in ("today", "previousBusinessDay"):
            day_info = result.get(day_key) or {}
            reg = day_info.get("regularMarket")
            if reg and reg.get("startTime") and reg.get("endTime"):
                start = datetime.fromisoformat(reg["startTime"])
                end = datetime.fromisoformat(reg["endTime"])
                if start <= now <= end:
                    fractional_cutoff = end - timedelta(minutes=62)
                    return {
                        "regular_open": True,
                        "fractional_open": start <= now <= fractional_cutoff,
                    }
        return {"regular_open": False, "fractional_open": False}

    def get_buying_power(self, currency: str = "USD") -> float:
        url = f"{self.base_url}/api/v1/buying-power"
        res = self._request("GET", url, include_account=True, params={"currency": currency})
        if not res.ok:
            raise RuntimeError(f"매수가능금액 조회 실패 ({res.status_code}): {res.text}")

        return float(res.json()["result"]["cashBuyingPower"])

    def get_sellable_quantity(self, symbol: str) -> str:
        """종목의 정확한 매도 가능 수량 문자열 조회 (소수점 포함)"""
        url = f"{self.base_url}/api/v1/sellable-quantity"
        res = self._request("GET", url, include_account=True, params={"symbol": symbol})
        if not res.ok:
            raise RuntimeError(f"판매가능수량 조회 실패 [{symbol}] ({res.status_code}): {res.text}")

        return str(res.json()["result"]["sellableQuantity"])

    def get_holdings(self) -> dict[str, dict]:
        url = f"{self.base_url}/api/v1/holdings"
        res = self._request("GET", url, include_account=True)
        if not res.ok:
            raise RuntimeError(f"보유주식 조회 실패 ({res.status_code}): {res.text}")

        items = res.json()["result"].get("items", [])
        us_holdings = {}
        for item in items:
            if item.get("marketCountry") == "US":
                qty = float(item["quantity"])
                if qty > 0:
                    us_holdings[item["symbol"]] = {
                        "qty": qty,
                        "qty_str": str(item["quantity"]),
                        "avg_price": float(item["averagePurchasePrice"]),
                        "last_price": float(item["lastPrice"]),
                        "market_value": float(item["marketValue"]["amount"]),
                    }
        return us_holdings

    def place_order(
        self,
        symbol: str,
        side: str,
        order_type: str = "MARKET",
        quantity: int | float | str | None = None,
        order_amount: float | None = None,
        price: float | None = None,
        client_order_id: str | None = None,
    ) -> dict:
        """
        주문 생성 (quantity와 order_amount 중 정확히 하나만 전달)
        - 소수점 매수: order_type='MARKET', side='BUY', order_amount=달러금액
        - 소수점 매도: order_type='MARKET', side='SELL', quantity=소수점수량(최대 6자리)
        """
        if (quantity is None) == (order_amount is None):
            raise ValueError("quantity와 order_amount 중 정확히 하나만 지정해야 합니다.")

        url = f"{self.base_url}/api/v1/orders"
        payload = {
            "symbol": symbol,
            "side": side,
            "orderType": order_type,
        }
        if client_order_id:
            payload["clientOrderId"] = client_order_id
        if quantity is not None:
            payload["quantity"] = quantity if isinstance(quantity, str) else format_us_quantity(float(quantity))
        if order_amount is not None:
            payload["orderAmount"] = f"{float(order_amount):.2f}"
        if price is not None:
            payload["price"] = format_us_price(price)

        res = self._request("POST", url, include_account=True, json=payload)
        if not res.ok:
            raise RuntimeError(f"주문 생성 실패 ({res.status_code}): {res.text}")

        return res.json()["result"]

    def create_stop_loss_order(
        self,
        symbol: str,
        quantity: int,
        trigger_price: float,
        expire_days: int = 90,
        client_order_id: str | None = None,
    ) -> dict:
        url = f"{self.base_url}/api/v1/conditional-orders"
        expire_date = (datetime.now() + timedelta(days=expire_days)).strftime("%Y-%m-%d")
        payload = {
            "symbol": symbol,
            "type": "SINGLE",
            "quantity": str(int(quantity)),
            "orderType": "MARKET",
            "expireDate": expire_date,
            "first": {
                "orderSide": "SELL",
                "triggerPrice": format_us_price(trigger_price),
            },
        }
        if client_order_id:
            payload["clientOrderId"] = client_order_id

        res = self._request("POST", url, include_account=True, json=payload)
        if not res.ok:
            raise RuntimeError(f"조건주문 손절 등록 실패 ({res.status_code}): {res.text}")

        return res.json()["result"]

    def cancel_conditional_order(self, conditional_order_id: str) -> bool:
        url = f"{self.base_url}/api/v1/conditional-orders/{conditional_order_id}"
        res = self._request("DELETE", url, include_account=True)
        if res.status_code in (200, 204):
            return True
        if res.status_code == 404:
            return False
        raise RuntimeError(f"조건주문 취소 실패 ({res.status_code}): {res.text}")
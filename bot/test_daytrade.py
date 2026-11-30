import os
import tempfile
import time
import unittest
from datetime import datetime, time as dtime
from unittest.mock import patch

import daytrade as dt


class FakeTossClient:
    """실제 API 대신 테스트 시나리오별 응답을 반환하는 가짜 클라이언트"""

    def __init__(self):
        self.base_url = "https://fake.toss"
        self.prices = {}
        self.sellable = {}
        self.order_details = {}
        self.placed_orders = []
        self.canceled_orders = []
        self._order_seq = 0

    def get_prices(self, symbols):
        return {s: self.prices[s] for s in symbols if s in self.prices}

    def get_sellable_quantity(self, symbol):
        return self.sellable.get(symbol, 0.0)

    def place_order(self, **kwargs):
        self._order_seq += 1
        oid = f"ORD-{self._order_seq}"
        self.placed_orders.append((oid, kwargs))
        return {"orderId": oid}

    def cancel_order(self, order_id):
        self.canceled_orders.append(order_id)
        return {"canceled": True}

    def _request(self, method, url, include_account=True):
        oid = url.rsplit("/", 1)[-1]
        detail = self.order_details.get(oid, {"status": "NEW", "execution": {}})

        class FakeResp:
            ok = True

            def json(self_inner):
                return {"result": detail}

        return FakeResp()


class TestDaytradeBugs(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.orig_state = dt.STATE_FILE
        self.orig_trades = dt.TRADES_CSV
        self.orig_signals = dt.SIGNALS_CSV
        self.orig_mode = dt.TRADING_MODE
        self.orig_ignore = set(dt.IGNORE_SYMBOLS)

        dt.STATE_FILE = os.path.join(self.tmpdir.name, "test_state.json")
        dt.TRADES_CSV = os.path.join(self.tmpdir.name, "test_trades.csv")
        dt.SIGNALS_CSV = os.path.join(self.tmpdir.name, "test_signals.csv")
        dt.TRADING_MODE = "live"
        dt.IGNORE_SYMBOLS = {"SOXL"}

        dt.pending_sell_syms.clear()
        dt.sell_cooldown_until.clear()
        dt.runtime_cache["vwap_cache"].clear()
        dt.runtime_cache["latest_prices"].clear()
        dt.runtime_cache["session"] = {"regular_open": True, "fractional_open": True}

        self.alerts = []
        self.p_alert = patch.object(dt, "send_alert", side_effect=lambda m: self.alerts.append(m))
        self.p_sleep = patch.object(dt.time, "sleep", return_value=None)
        self.p_main_syms = patch.object(dt, "get_main_bot_symbols", return_value={"NVDA"})
        self.p_alert.start()
        self.p_sleep.start()
        self.p_main_syms.start()

    def tearDown(self):
        self.p_alert.stop()
        self.p_sleep.stop()
        self.p_main_syms.stop()
        dt.STATE_FILE = self.orig_state
        dt.TRADES_CSV = self.orig_trades
        dt.SIGNALS_CSV = self.orig_signals
        dt.TRADING_MODE = self.orig_mode
        dt.IGNORE_SYMBOLS = self.orig_ignore
        self.tmpdir.cleanup()

    def test_1_partial_sell_keeps_remaining_position_and_cost(self):
        """[버그 1] 매도 부분체결 시 포지션 전체 삭제 방지 및 잔여 수량/원가 비례 차감"""
        today = "2026-11-27"
        state = dt.load_state(today)
        state["positions"]["PLTR"] = {
            "qty": 10.0,
            "entry_price": 10.0,
            "high_price": 10.0,
            "cost_usd": 100.0,
            "stop_price": 9.65,
            "target_price": 10.40,
            "trailing_active": False,
            "entry_ts": time.time() - 300,
            "missing_sync_count": 0,
        }
        dt.save_json(dt.STATE_FILE, state)

        client = FakeTossClient()
        client.sellable["PLTR"] = 10.0
        # 10주 중 4주만 부분체결되고 시간 초과된 상황
        client.order_details["ORD-1"] = {
            "status": "PARTIALLY_FILLED",
            "execution": {
                "filledQuantity": 4.0,
                "averageFilledPrice": 9.60,
                "filledAmount": 38.40,
                "commission": 0.04,
                "tax": 0.0,
            },
        }

        dt.pending_sell_syms.add("PLTR")
        dt._execute_live_sell_worker(
            client, today, "2026-11-27 23:45:00",
            "PLTR", dict(state["positions"]["PLTR"]), 9.60, "STOP_LOSS", True
        )

        updated = dt.load_state(today)
        self.assertIn("PLTR", updated["positions"], "부분체결 후 잔여 포지션이 삭제되면 안 됨")
        self.assertAlmostEqual(updated["positions"]["PLTR"]["qty"], 6.0, places=4)
        self.assertAlmostEqual(updated["positions"]["PLTR"]["cost_usd"], 60.0, places=4)
        self.assertIn("ORD-1", client.canceled_orders, "미완료 주문 취소 시도가 있어야 함")
        self.assertIn("PLTR", dt.sell_cooldown_until, "재시도 쿨다운이 설정되어야 함")
        self.assertNotIn("PLTR", dt.pending_sell_syms)

    def test_2_sell_zero_fill_does_not_delete_position(self):
        """[버그 2] 매도 체결수량 0이면 포지션 유지 + 쿨다운 설정"""
        today = "2026-11-27"
        state = dt.load_state(today)
        state["positions"]["AMD"] = {
            "qty": 5.0, "entry_price": 100.0, "high_price": 100.0,
            "cost_usd": 500.0, "stop_price": 96.5, "target_price": 104.0,
            "trailing_active": False, "entry_ts": time.time() - 300,
        }
        dt.save_json(dt.STATE_FILE, state)

        client = FakeTossClient()
        client.sellable["AMD"] = 5.0
        client.order_details["ORD-1"] = {"status": "NEW", "execution": {}}

        dt.pending_sell_syms.add("AMD")
        dt._execute_live_sell_worker(
            client, today, "2026-11-27 23:45:00",
            "AMD", dict(state["positions"]["AMD"]), 96.0, "STOP_LOSS", True
        )

        updated = dt.load_state(today)
        self.assertIn("AMD", updated["positions"], "체결수량 0인데 포지션이 삭제됨")
        self.assertIn("AMD", dt.sell_cooldown_until)

    def test_3_sync_empty_response_and_grace_and_two_misses(self):
        """[버그 3] 빈 잔고({}) 방어, 120초 신규 유예, 연속 2회 미보유 시에만 삭제"""
        today = "2026-11-27"
        now_ts = time.time()
        state = dt.load_state(today)
        state["positions"]["NEW_SYM"] = {
            "qty": 1.0, "entry_price": 10.0, "cost_usd": 10.0,
            "stop_price": 9.65, "target_price": 10.4, "entry_ts": now_ts - 10,  # 10초 전 매수
            "missing_sync_count": 0,
        }
        state["positions"]["OLD_SYM"] = {
            "qty": 1.0, "entry_price": 10.0, "cost_usd": 10.0,
            "stop_price": 9.65, "target_price": 10.4, "entry_ts": now_ts - 300,  # 5분 전 매수
            "missing_sync_count": 0,
        }
        dt.save_json(dt.STATE_FILE, state)

        # 1) 빈 응답({}) -> 둘 다 유지되어야 함
        dt.sync_live_positions_with_account(state, {})
        self.assertIn("NEW_SYM", state["positions"])
        self.assertIn("OLD_SYM", state["positions"])

        # 2) 다른 종목만 있는 응답 1회차 -> NEW_SYM은 유예, OLD_SYM은 1회 미보유로 유지
        dt.sync_live_positions_with_account(state, {"AAPL": {"quantity": 1}})
        self.assertIn("NEW_SYM", state["positions"])
        self.assertIn("OLD_SYM", state["positions"])
        self.assertEqual(state["positions"]["OLD_SYM"]["missing_sync_count"], 1)

        # 3) 2회차 미보유 -> NEW_SYM은 여전히 유예 유지, OLD_SYM은 삭제
        dt.sync_live_positions_with_account(state, {"AAPL": {"quantity": 1}})
        self.assertIn("NEW_SYM", state["positions"])
        self.assertNotIn("OLD_SYM", state["positions"])

    def test_4_orphan_position_adoption_and_protection(self):
        """[버그 4] 고아 포지션 자동 복구 (단, IGNORE/메인봇 종목은 침범 금지)"""
        today = "2026-11-27"
        state = dt.load_state(today)
        state["traded_today"] = ["ORPHAN", "SOXL", "NVDA"]
        dt.save_json(dt.STATE_FILE, state)

        holdings = {
            "ORPHAN": {"quantity": 20.0, "averagePrice": 3.0},  # 복구 대상
            "SOXL": {"quantity": 5.0, "averagePrice": 30.0},    # IGNORE 제외
            "NVDA": {"quantity": 2.0, "averagePrice": 140.0},   # 메인봇 제외
            "EXTERNAL": {"quantity": 10.0, "averagePrice": 50.0},  # traded_today 아님
        }
        dt.sync_live_positions_with_account(state, holdings)

        self.assertIn("ORPHAN", state["positions"])
        self.assertAlmostEqual(state["positions"]["ORPHAN"]["stop_price"], 3.0 * (1 - dt.MAX_STOP_PCT))
        self.assertAlmostEqual(state["positions"]["ORPHAN"]["target_price"], 3.0 * (1 + dt.MIN_TARGET_PCT))
        self.assertNotIn("SOXL", state["positions"])
        self.assertNotIn("NVDA", state["positions"])
        self.assertNotIn("EXTERNAL", state["positions"])

    def test_5_min_target_4pct_and_trailing_stop_activation(self):
        """[버그 5] 최소 +4% 목표가 보장 + +2% 도달 후 고점 대비 -1.5% 트레일링"""
        # 손절폭이 1%로 좁아도 목표가는 최소 +4%
        stop_px, target_px = dt.calc_stop_and_target(base_price=10.0, vwap=9.90, atr=0.05)
        self.assertAlmostEqual(target_px, 10.40, places=4)

        # Paper 모드로 트레일링 동작 검증
        dt.TRADING_MODE = "paper"
        today = "2026-11-27"
        state = dt.load_state(today)
        state["positions"]["TEST"] = {
            "qty": 10.0, "entry_price": 10.0, "high_price": 10.0,
            "cost_usd": 100.0, "stop_price": 9.65, "target_price": 10.40,
            "trailing_active": False, "entry_ts": time.time(),
        }
        dt.save_json(dt.STATE_FILE, state)

        fake_now = datetime(2026, 11, 27, 10, 30, tzinfo=dt.ET)
        with patch.object(dt, "now_et", return_value=fake_now):
            # 1) +3.5% 급등 ($10.35) -> 트레일링 활성화 & high_price 갱신
            dt.runtime_cache["vwap_cache"]["TEST"] = {"vwap": 10.05, "close": 10.35, "ts": time.time()}
            dt.monitor_positions(None)
            s1 = dt.load_state(today)
            self.assertTrue(s1["positions"]["TEST"]["trailing_active"])
            self.assertAlmostEqual(s1["positions"]["TEST"]["high_price"], 10.35)

            # 2) 고점($10.35) 대비 -1.5% 이하($10.18)로 하락 -> TRAILING_STOP_VWAP 청산
            dt.runtime_cache["vwap_cache"]["TEST"] = {"vwap": 10.05, "close": 10.18, "ts": time.time()}
            dt.monitor_positions(None)
            s2 = dt.load_state(today)
            self.assertNotIn("TEST", s2["positions"], "고점 대비 -1.5% 이탈 시 트레일링 청산되어야 함")

    def test_6_early_close_cutoffs(self):
        """[버그 6] 조기 마감일(블랙프라이데이) 11:00 / 12:50 자동 전환"""
        no_entry, force_close = dt.get_session_cutoffs("2026-11-27")
        self.assertEqual(no_entry, dtime(11, 0))  # research 변경: 12:00 -> 11:00
        self.assertEqual(force_close, dtime(12, 50))

        no_entry_norm, force_close_norm = dt.get_session_cutoffs("2026-11-30")
        self.assertEqual(no_entry_norm, dtime(11, 0))  # research 변경: 14:00 -> 11:00
        self.assertEqual(force_close_norm, dtime(14, 50))


if __name__ == "__main__":
    unittest.main(verbosity=2)
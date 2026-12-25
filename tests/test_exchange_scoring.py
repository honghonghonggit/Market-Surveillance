"""거래소 기록용 피처와 채점."""

import pandas as pd

from surveillance.exchange.features import build_exchange_features
from surveillance.exchange.scoring import score
from surveillance.generator.events import EventType, GroundTruthLabel, Label, OrderEvent, Side


def _order(ts, oid, account, side, price=500, qty=5, kind=EventType.NEW):
    return OrderEvent(oid, ts, kind, oid, account, "MINI", side, price, qty)


def _trade(ts, taker, maker, qty=5):
    (toid, tacc), (moid, macc) = taker, maker
    return OrderEvent(toid, ts, EventType.TRADE, toid, tacc, "MINI", Side.BUY, 500, qty, moid, toid, macc, tacc)


def _row(frame, account):
    return frame[frame["account_id"] == account].iloc[0]


def test_two_sided_quotes_differ_from_one_sided_stack():
    ev = [_order(i, i, "maker", Side.BUY if i % 2 else Side.SELL, 500 + i) for i in range(6)]
    ev += [_order(10 + i, 10 + i, "layer", Side.BUY, 490 - i) for i in range(6)]
    f = build_exchange_features(ev, 1_000)
    assert _row(f, "maker")["side_balance"] == 1.0
    assert _row(f, "layer")["side_balance"] == 0.0


def test_arranged_trade_between_two_accounts():
    ev = [_order(0, 1, "a", Side.SELL), _trade(10, (2, "b"), (1, "a"))]
    f = build_exchange_features(ev, 1_000)
    assert _row(f, "a")["arranged_qty"] == _row(f, "b")["arranged_qty"] == 5
    assert _row(f, "a")["self_trade_count"] == 0


def test_ordinary_trades_are_not_arranged():
    old = [_order(0, 1, "a", Side.SELL), _trade(5_000, (2, "b"), (1, "a"))]            # 오래 걸려 있던 주문
    partial = [_order(0, 1, "a", Side.SELL, qty=9), _trade(10, (2, "b"), (1, "a"))]    # 일부만 체결
    larger = [_order(0, 1, "a", Side.SELL), _trade(10, (2, "b"), (1, "a")),
              _order(10, 2, "b", Side.BUY, qty=3)]                                     # 산 쪽 수량이 더 컸다
    for ev in (old, partial, larger):
        assert build_exchange_features(ev, 10_000)["arranged_qty"].sum() == 0


def test_only_quick_cancels_count():
    ev = [_order(0, 1, "a", Side.BUY), _order(0, 2, "a", Side.BUY),
          _order(500, 1, "a", Side.BUY, kind=EventType.CANCEL),
          _order(15_000, 2, "a", Side.BUY, kind=EventType.CANCEL)]
    assert build_exchange_features(ev, 60_000).iloc[0]["fast_cancel_qty"] == 5


def test_score_counts_episodes_not_windows():
    ev = [_order(100, 1, "a", Side.SELL), _trade(200, (2, "b"), (1, "a")),   # 2인조 조작 한 건
          _order(300, 3, "c", Side.BUY),                                     # 놓치는 조작
          _order(400, 4, "m", Side.BUY)]                                     # 정상
    labels = [GroundTruthLabel(1, Label.WASH_TRADING, "wash-pair-00"),
              GroundTruthLabel(2, Label.WASH_TRADING, "wash-pair-00"),
              GroundTruthLabel(3, Label.SPOOFING, "spoof-00")]
    alerts = pd.DataFrame({"account_id": ["b", "m", "a"], "window": [0, 0, 7]})
    s = score(ev, labels, {"m": "MAKER"}, alerts, 1_000)
    assert s.caught == {"wash-pair": 1, "spoof": 0} and s.total == {"wash-pair": 1, "spoof": 1}
    assert s.false_by_role == {"MAKER": 1, "NORMAL": 1}  # 조작이 끝난 뒤 울린 알림도 잘못된 것이다
    assert s.missed == ["spoof-00"] and s.latency_ms == 900
    assert s.recall == 0.5 and round(s.precision, 3) == 0.333

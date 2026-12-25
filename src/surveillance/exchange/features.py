"""거래소 기록에서 추가로 필요했던 피처.

기존 피처(account_features)는 그대로 두고 옆에 붙인다. 셋 다 합성 데이터에는 없던 상황 때문에 생겼다.
- side_balance    : 신규 주문의 매수·매도 균형(0=한쪽만, 1=똑같이). 시장조성자는 양쪽에 내고 레이어링은 한쪽에 쌓는다.
- arranged_qty    : 짜고 친 듯한 체결의 수량 합. 호가창에 걸린 지 ARRANGED_MS도 안 된 주문을 똑같은 수량의 주문이
                    통째로 가져간 체결만 센다(같은 시각·같은 가격·같은 수량). 두 계좌가 짜면 자기체결은 0이라 따로 필요하다.
- fast_cancel_qty : 낸 지 얼마 안 돼(FAST_CANCEL_MS 이내) 취소한 수량의 합. 잠깐 보여 주고 거두는 허위 호가의 흔적이다.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable, List

import pandas as pd

from ..detection.ml import FEATURE_COLS
from ..features.account_features import build_features
from ..features.windows import window_index
from ..generator.events import EventType, OrderEvent, Side

FAST_CANCEL_MS = 10_000
ARRANGED_MS = 1_000
EXTRA_COLS: List[str] = ["side_balance", "arranged_qty", "fast_cancel_qty"]
EXCHANGE_FEATURE_COLS: List[str] = FEATURE_COLS + EXTRA_COLS


def build_exchange_features(events: Iterable[OrderEvent], window_ms: int) -> pd.DataFrame:
    """기존 (계좌, 윈도우) 피처에 추가 피처를 붙인 테이블."""
    events = list(events)
    sides = defaultdict(Counter)
    arranged = Counter()
    fast_cancel = Counter()
    placed = {}  # 호가창에 걸린 주문 → (시각, 수량)
    taken = Counter()  # 들어오면서 바로 체결된 수량
    for e in events:
        if e.event_type is EventType.TRADE:
            taken[e.taker_order_id] += e.quantity
    rested = {e.order_id for e in events if e.event_type is EventType.NEW}

    for e in events:
        w = window_index(e.ts, window_ms)
        if e.event_type is EventType.NEW:
            placed[e.order_id] = (e.ts, e.quantity)
            sides[(e.account_id, w)][e.side] += 1
        elif e.event_type is EventType.CANCEL:
            # 기록이 시작되기 전에 낸 주문은 나이를 모르므로 세지 않는다
            if e.order_id in placed and e.ts - placed[e.order_id][0] <= FAST_CANCEL_MS:
                fast_cancel[(e.account_id, w)] += e.quantity
        elif e.maker_order_id in placed:
            since, quantity = placed[e.maker_order_id]
            whole = e.quantity == quantity == taken[e.taker_order_id] and e.taker_order_id not in rested
            if whole and e.ts - since <= ARRANGED_MS:
                for account in {e.maker_account, e.taker_account}:
                    arranged[(account, w)] += e.quantity

    def balance(key) -> float:
        buy, sell = sides[key][Side.BUY], sides[key][Side.SELL]
        return min(buy, sell) / max(buy, sell) if buy or sell else 0.0

    out = build_features(events, window_ms)
    keys = list(zip(out["account_id"], out["window"]))
    out["side_balance"] = [balance(k) for k in keys]
    out["arranged_qty"] = [arranged[k] for k in keys]
    out["fast_cancel_qty"] = [fast_cancel[k] for k in keys]
    return out

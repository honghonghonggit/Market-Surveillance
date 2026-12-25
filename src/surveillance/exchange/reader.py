"""MINI-Exchange가 내보낸 거래 기록(CSV)을 OrderEvent 스트림으로 바꾼다.

두 시스템의 기록 방식이 다르다. 거래소는 "주문이 접수됨(ORDER)"을 원래 수량으로 적고 체결을 뒤이어 적지만,
탐지기의 NEW는 "즉시 체결되고 *남은* 수량이 호가창에 걸림"이다. 그래서 같은 명령(seq)의 체결을 빼고
남은 수량이 있을 때만 NEW를 만든다. 시장가 주문은 호가창에 걸리지 않으므로 NEW가 없다.

정답은 거래 기록에 없고 별도 파일로만 받는다(라벨 누설 차단은 합성 데이터와 같다).
"""

from __future__ import annotations

import csv
import gzip
from itertools import groupby
from pathlib import Path
from typing import Dict, List

from ..generator.events import EventType, GroundTruthLabel, Label, OrderEvent, Side

SYMBOL = "MINI"
TICK_WON = 100  # MINI-Exchange 봇들의 호가 단위(원). 탐지기는 가격을 정수 틱으로 다룬다


def _rows(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def read_events(path: str | Path) -> List[OrderEvent]:
    """거래 기록을 이벤트 목록으로 변환. ts는 첫 기록을 0으로 하는 ms."""
    events: List[OrderEvent] = []
    start = None

    def add(row, event_type: EventType, quantity: int, **contra) -> None:
        price = int(row["price"])
        if price % TICK_WON:
            raise ValueError(f"호가 단위({TICK_WON}원)에 맞지 않는 가격: {price}")
        events.append(OrderEvent(
            seq=len(events), ts=int(row["ts"]) - start, event_type=event_type,
            order_id=int(row["order_id"]), account_id=row["account_id"], symbol=SYMBOL,
            side=Side(row["side"]), price=price // TICK_WON, quantity=quantity, **contra,
        ))

    for _, group in groupby(_rows(Path(path)), key=lambda r: r["seq"]):
        rows = list(group)
        if start is None:
            start = int(rows[0]["ts"])
        order = rows[0] if rows[0]["event"] == "ORDER" else None
        filled = 0
        for row in rows:
            quantity = int(row["quantity"])
            if row["event"] == "TRADE":
                filled += quantity
                add(row, EventType.TRADE, quantity,
                    maker_order_id=int(row["contra_order_id"]), taker_order_id=int(row["order_id"]),
                    maker_account=row["contra_account_id"], taker_account=row["account_id"])
            elif row["event"] == "CANCEL":
                add(row, EventType.CANCEL, quantity)
        if order is not None and order["type"] == "LIMIT" and int(order["quantity"]) > filled:
            add(order, EventType.NEW, int(order["quantity"]) - filled)
    return events


def read_labels(path: str | Path) -> List[GroundTruthLabel]:
    """조작 봇이 남긴 정답(order_id, label, episode_id)."""
    return [GroundTruthLabel(int(r["order_id"]), Label(r["label"]), r["episode_id"]) for r in _rows(Path(path))]


def read_roles(path: str | Path) -> Dict[str, str]:
    """계좌의 실제 역할. 채점 뒤 "누구를 잘못 잡았나"를 볼 때만 쓴다. 없는 계좌는 보통 투자자다."""
    return {r["account_id"]: r["role"] for r in _rows(Path(path))}

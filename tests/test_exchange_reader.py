"""MINI-Exchange 거래 기록 → OrderEvent 변환."""

import gzip

import pytest

from surveillance.exchange.reader import read_events, read_labels
from surveillance.generator.events import EventType, Label, Side

HEADER = "seq,ts,event,order_id,account_id,side,type,price,quantity,contra_order_id,contra_account_id\n"


def _events(tmp_path, body):
    path = tmp_path / "events.csv"
    path.write_text(HEADER + body, encoding="utf-8")
    return read_events(path)


def test_partial_fill_leaves_only_the_remainder_as_new(tmp_path):
    ev = _events(tmp_path, (
        "3,1000,ORDER,1,7,SELL,LIMIT,50000,4,,\n"
        "4,1500,ORDER,2,8,BUY,LIMIT,50100,10,,\n"
        "4,1500,TRADE,2,8,BUY,,50000,4,1,7\n"
        "5,1800,CANCEL,2,8,BUY,,50100,6,,\n"
    ))
    assert [(e.event_type, e.ts, e.order_id, e.price, e.quantity) for e in ev] == [
        (EventType.NEW, 0, 1, 500, 4),
        (EventType.TRADE, 500, 2, 500, 4),
        (EventType.NEW, 500, 2, 501, 6),
        (EventType.CANCEL, 800, 2, 501, 6),
    ]
    trade = ev[1]
    assert (trade.maker_order_id, trade.maker_account) == (1, "7")
    assert (trade.taker_order_id, trade.taker_account, trade.side) == (2, "8", Side.BUY)
    assert not trade.is_self_trade


def test_filled_and_market_orders_never_rest(tmp_path):
    ev = _events(tmp_path, (
        "1,0,ORDER,1,7,SELL,LIMIT,50000,4,,\n"
        "2,1,ORDER,2,7,BUY,LIMIT,50000,4,,\n"
        "2,1,TRADE,2,7,BUY,,50000,4,1,7\n"
        "3,2,ORDER,3,8,BUY,MARKET,0,5,,\n"
    ))
    assert [e.event_type for e in ev] == [EventType.NEW, EventType.TRADE]
    assert ev[1].is_self_trade


def test_trades_without_an_incoming_order(tmp_path):
    """VI 해제 때의 일괄 체결은 새 주문 없이 체결만 여러 건 나온다."""
    ev = _events(tmp_path, "9,5,TRADE,4,8,SELL,,50000,1,3,7\n9,5,TRADE,6,8,SELL,,50000,2,3,7\n")
    assert [(e.event_type, e.quantity) for e in ev] == [(EventType.TRADE, 1), (EventType.TRADE, 2)]


def test_off_tick_price_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        _events(tmp_path, "1,0,ORDER,1,7,SELL,LIMIT,50050,4,,\n")


def test_labels_are_read_from_a_separate_gzip_file(tmp_path):
    path = tmp_path / "labels.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write("order_id,label,episode_id\n5,LAYERING,layer-00\n")
    (label,) = read_labels(path)
    assert (label.order_id, label.label, label.episode_id) == (5, Label.LAYERING, "layer-00")

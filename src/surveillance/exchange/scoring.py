"""거래소 기록용 채점.

기존 평가는 (계좌, 윈도우) 칸을 세지만, 윈도우 길이를 바꾸면 칸 수 자체가 달라져 서로 비교할 수 없다.
그래서 여기서는 윈도우와 무관한 "조작 몇 건 중 몇 건을 잡았나"와 "잘못 울린 알림이 몇 번인가"로 센다.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Set, Tuple

import pandas as pd

from ..features.windows import window_index
from ..generator.events import EventType, GroundTruthLabel, OrderEvent

Key = Tuple[str, int]  # (account_id, window)


@dataclass
class Score:
    caught: Dict[str, int]       # 조작 종류 → 잡은 건수
    total: Dict[str, int]        # 조작 종류 → 전체 건수
    alerts: int                  # 울린 알림 수
    false_alerts: int            # 그중 조작이 아니었던 것
    false_by_role: Dict[str, int]
    missed: List[str]
    latency_ms: float            # 조작 시작부터 첫 알림까지의 중앙값(잡은 것만)

    @property
    def recall(self) -> float:
        return sum(self.caught.values()) / sum(self.total.values())

    @property
    def precision(self) -> float:
        return 1 - self.false_alerts / self.alerts if self.alerts else 0.0


def score(
    events: Iterable[OrderEvent],
    labels: Iterable[GroundTruthLabel],
    roles: Dict[str, str],
    alerts: pd.DataFrame,
    window_ms: int,
) -> Score:
    """alerts(account_id, window)를 정답과 맞춰 본다.

    조작 주문의 이벤트가 있던 (계좌, 윈도우)에서 울린 알림만 맞은 것이다. 2인조 조작은 둘 중 하나만 잡아도
    그 건을 잡은 것으로 친다.
    """
    episode_of = {l.order_id: l.episode_id for l in labels}
    truth: Dict[Key, Set[str]] = defaultdict(set)
    started: Dict[str, int] = {}
    for e in events:
        if e.event_type is EventType.TRADE:
            sides = [(e.maker_order_id, e.maker_account), (e.taker_order_id, e.taker_account)]
        else:
            sides = [(e.order_id, e.account_id)]
        for order_id, account in sides:
            episode = episode_of.get(order_id)
            if episode is not None:
                truth[(account, window_index(e.ts, window_ms))].add(episode)
                started.setdefault(episode, e.ts)

    first_alert: Dict[str, int] = {}
    false_by_role: Dict[str, int] = defaultdict(int)
    keys = sorted(zip(alerts["account_id"], alerts["window"]), key=lambda k: k[1])
    for key in keys:
        for episode in truth.get(key, ()):
            first_alert.setdefault(episode, (key[1] + 1) * window_ms)  # 윈도우가 끝나야 알 수 있다
        if key not in truth:
            false_by_role[roles.get(key[0], "NORMAL")] += 1

    caught: Dict[str, int] = defaultdict(int)
    total: Dict[str, int] = defaultdict(int)
    for episode in started:
        kind = episode.rsplit("-", 1)[0]
        total[kind] += 1
        caught[kind] += episode in first_alert
    delays = pd.Series([first_alert[e] - started[e] for e in first_alert], dtype=float)
    return Score(
        caught=dict(caught), total=dict(total), alerts=len(keys),
        false_alerts=sum(false_by_role.values()), false_by_role=dict(false_by_role),
        missed=sorted(set(started) - set(first_alert)), latency_ms=float(delays.median()),
    )

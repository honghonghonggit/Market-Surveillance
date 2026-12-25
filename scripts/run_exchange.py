"""MINI-Exchange 거래 기록으로 탐지기를 다시 검증한다.

직접 만든 거래소에서 보통 투자자·시장조성자·조작 봇이 실제로 거래한 기록을 쓴다. 모두 가상 거래다.
- 기록 두 벌은 시드가 다른 별개의 실행이다. 고치고 고르는 일은 전부 run1에서만 하고, run2는 채점에만 쓴다.
- 윈도우 길이는 run1 안에서 계좌를 나눈 교차검증으로 고른다(같은 계좌가 학습과 검증에 함께 들어가지 않는다).

실행:  python scripts/run_exchange.py   (약 1~2분)
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from surveillance.detection.analysis import build_episode_table  # noqa: E402
from surveillance.detection.evaluate import build_truth  # noqa: E402
from surveillance.detection.ml import FEATURE_COLS, MLConfig, build_labeled_frame, time_split  # noqa: E402
from surveillance.detection.rules import predict  # noqa: E402
from surveillance.exchange.features import EXCHANGE_FEATURE_COLS, EXTRA_COLS, build_exchange_features  # noqa: E402
from surveillance.exchange.reader import read_events, read_labels, read_roles  # noqa: E402
from surveillance.exchange.scoring import Score, score  # noqa: E402
from surveillance.features.account_features import build_features  # noqa: E402
from surveillance.features.windows import DEFAULT_WINDOW_MS  # noqa: E402
from surveillance.generator.dataset import DatasetConfig, generate_dataset  # noqa: E402
from surveillance.generator.injectors import InjectionConfig  # noqa: E402

SAMPLES = ROOT / "samples" / "mini-exchange"
WINDOWS = (500, 2_000, 5_000, 10_000, 20_000)
KINDS = {"spoof": "스푸핑", "layer": "레이어링", "wash-self": "워시(혼자)", "wash-pair": "워시(2인조)"}
ROLES = {"NORMAL": "보통 투자자", "MAKER": "시장조성자"}


class Run:
    def __init__(self, name: str):
        self.events = read_events(SAMPLES / f"{name}-events.csv.gz")
        self.labels = read_labels(SAMPLES / f"{name}-labels.csv.gz")
        self.roles = read_roles(SAMPLES / f"{name}-accounts.csv.gz")
        self._frames = {}

    def frame(self, window_ms: int):
        if window_ms not in self._frames:
            self._frames[window_ms] = build_labeled_frame(
                build_exchange_features(self.events, window_ms), build_truth(self.events, self.labels, window_ms))
        return self._frames[window_ms]

    def score(self, alerts, window_ms: int) -> Score:
        return score(self.events, self.labels, self.roles, alerts, window_ms)


def forest(seed: int = MLConfig.random_state) -> RandomForestClassifier:
    """detection/ml.py와 같은 설정. 결과는 같고 코어만 더 쓴다."""
    return RandomForestClassifier(n_estimators=MLConfig.n_estimators, random_state=seed,
                                  class_weight="balanced", n_jobs=-1)


def f1(s: Score) -> float:
    return 2 * s.precision * s.recall / (s.precision + s.recall) if s.recall and s.precision else 0.0


def cross_validate(run: Run, cols, window_ms: int) -> Score:
    d = run.frame(window_ms)
    alert = np.zeros(len(d), dtype=bool)
    for a, b in GroupKFold(5, shuffle=True, random_state=0).split(d, groups=d["account_id"]):
        alert[b] = forest().fit(d.iloc[a][cols], d.iloc[a]["is_manip"]).predict(d.iloc[b][cols]) == 1
    return run.score(d[alert], window_ms)


def rule_alerts(run: Run, window_ms: int):
    p = predict(run.frame(window_ms))
    return p[p["is_alert"]]


def ml_alerts(model, run: Run, cols, window_ms: int):
    d = run.frame(window_ms)
    return d[model.predict(d[cols]) == 1]


def synthetic_model() -> RandomForestClassifier:
    """run_phase2.py가 쓰는 것과 같은 합성 데이터로 학습한 기존 모델."""
    data = generate_dataset(DatasetConfig(
        seed=42, duration=40_000, num_spoofing_episodes=20, num_wash_episodes=20, num_layering_episodes=20,
        injection=InjectionConfig(randomize_intensity=True, camouflage=True, spoof_qty_range=(10, 90),
                                  layering_levels_range=(2, 8), wash_trades_range=(1, 7))))
    train, _ = time_split(build_labeled_frame(build_features(data.events), build_truth(data.events, data.labels)))
    return forest().fit(train[FEATURE_COLS], train["is_manip"])


def show(name: str, s: Score) -> None:
    kinds = "  ".join(f"{label} {s.caught[k]}/{s.total[k]}" for k, label in KINDS.items())
    who = Counter()
    for role, n in s.false_by_role.items():
        who[ROLES.get(role, "조작 계좌의 평소 거래")] += n
    detail = ", ".join(f"{r} {n}" for r, n in who.most_common())
    first = f"  |  첫 알림까지 {s.latency_ms / 1000:.1f}초" if sum(s.caught.values()) else ""
    print(f"{name}\n    찾음 {sum(s.caught.values())}/{sum(s.total.values())}  ({kinds})")
    print(f"    알림 {s.alerts}번 중 잘못 울린 것 {s.false_alerts}번{f' ({detail})' if detail else ''}{first}")


def main() -> None:
    tune, test = Run("run1"), Run("run2")
    for name, run in (("run1(고치는 데 사용)", tune), ("run2(채점 전용)", test)):
        print(f"{name}: 이벤트 {len(run.events):,}건, 계좌 {run.frame(DEFAULT_WINDOW_MS)['account_id'].nunique()}개, "
              f"{(run.events[-1].ts - run.events[0].ts) / 60_000:.1f}분")

    print("\n[1] 윈도우 길이 고르기 (run1만 사용, 괄호는 찾은 비율 / 알림이 맞은 비율)")
    candidates = {
        "기존 규칙": lambda w: tune.score(rule_alerts(tune, w), w),
        "기존 피처로 재학습": lambda w: cross_validate(tune, FEATURE_COLS, w),
        "피처 3개 추가": lambda w: cross_validate(tune, EXCHANGE_FEATURE_COLS, w),
    }
    chosen = {}
    for name, run_window in candidates.items():
        scores = {w: run_window(w) for w in WINDOWS}
        chosen[name] = max(WINDOWS, key=lambda w: f1(scores[w]))
        cells = "  ".join(f"{w / 1000:g}초 {f1(s):.2f}({s.recall:.2f}/{s.precision:.2f})" for w, s in scores.items())
        print(f"  {name}: {cells}  → {chosen[name] / 1000:g}초")

    print("\n[2] run2 채점")
    w = DEFAULT_WINDOW_MS
    show("기존 규칙 그대로 (0.5초)", test.score(rule_alerts(test, w), w))
    show("기존 모델 그대로 (0.5초, 합성 데이터로 학습)",
         test.score(ml_alerts(synthetic_model(), test, FEATURE_COLS, w), w))
    w = chosen["기존 규칙"]
    show(f"기존 규칙, 윈도우만 변경 ({w / 1000:g}초)", test.score(rule_alerts(test, w), w))
    for name, cols in (("기존 피처로 재학습", FEATURE_COLS), ("피처 3개 추가", EXCHANGE_FEATURE_COLS)):
        w = chosen[name]
        d = tune.frame(w)
        model = forest().fit(d[cols], d["is_manip"])
        result = test.score(ml_alerts(model, test, cols, w), w)
        show(f"{name} ({w / 1000:g}초)", result)

    print(f"\n[3] 추가한 피처를 하나씩 빼면 (run2, {w / 1000:g}초)")
    for left_out in EXTRA_COLS:
        some = [c for c in cols if c != left_out]
        show(f"{left_out} 없이", test.score(ml_alerts(forest().fit(d[some], d["is_manip"]), test, some, w), w))

    print("\n[4] 놓친 조작은 약한 것이었나 (마지막 방법, 레이어링은 주문을 쌓은 가격 수, 스푸핑은 주문 하나의 수량)")
    episodes = build_episode_table(test.events, test.labels)
    episodes["missed"] = episodes["episode_id"].isin(result.missed)
    for pattern in ("LAYERING", "SPOOFING"):
        rows = episodes[episodes["pattern"] == pattern]
        for name, part in (("찾음", rows[~rows["missed"]]), ("놓침", rows[rows["missed"]])):
            print(f"  {pattern} {name} {len(part)}건: {sorted(part['intensity'])}")

    others = [test.score(ml_alerts(forest(s).fit(d[cols], d["is_manip"]), test, cols, w), w) for s in range(1, 6)]
    print("\n[5] 마지막 방법을 모델 시드만 바꿔 5번 더: 찾음 "
          + ", ".join(str(sum(s.caught.values())) for s in others)
          + " / 잘못 울림 " + ", ".join(str(s.false_alerts) for s in others))


if __name__ == "__main__":
    main()

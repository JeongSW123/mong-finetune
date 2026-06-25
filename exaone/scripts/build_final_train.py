#!/usr/bin/env python3
"""최종 학습셋 조립 — 베이스 정제/다운샘플 + 서비스(task) 데이터 업샘플로 믹스 재조정.

왜 필요한가
-----------
서비스용 task 데이터(quest/caption/reply/manual)는 다 합쳐 수백 건인데,
베이스(롤플레이 77k + 문체 29k = 약 106k)가 압도한다. 그래서 학습셋에서
서비스 말투는 ~0.5% 에 불과해, 모델이 "서비스 말투"가 아니라 "일반 롤플레이
말투"를 학습하고 ~냥 같은 누수가 굳는다.

이 스크립트는
  1) 베이스를 conditioning_filter 로 정제(비한국어 + 선언 없는 말투 누수 제거)하고
     캡(개수 상한)으로 다운샘플,
  2) 서비스(task) 데이터를 --task-repeat 배 업샘플,
  3) 둘을 섞고 셔플해 새 final 파일로 저장한다.
원본 final_train.jsonl 은 건드리지 않고 새 파일로 만든다(비파괴).

사용법
------
    python build_final_train.py            # 기본값으로 ../data/final/final_train_rebalanced.jsonl 생성
    python build_final_train.py --roleplay-max 20000 --task-repeat 12
    python build_final_train.py --report-only   # 조립 결과 구성만 보고 저장 안 함
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conditioning_filter import reason_to_drop  # noqa: E402  (같은 scripts/ 폴더)

_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA = os.path.normpath(os.path.join(_HERE, "..", "data"))


def _p(*parts: str) -> str:
    return os.path.join(_DATA, *parts)


def load_jsonl(path: str) -> list[str]:
    if not os.path.exists(path):
        print(f"  (없음, 건너뜀) {path}", file=sys.stderr)
        return []
    with open(path, encoding="utf-8") as f:
        return [ln.rstrip("\n") for ln in f if ln.strip()]


def filter_base(lines: list[str], min_hangul: float) -> list[str]:
    """비한국어 + 선언 없는 말투 누수를 제거한 줄만 반환."""
    kept = []
    for ln in lines:
        try:
            messages = json.loads(ln)["messages"]
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        if reason_to_drop(messages, min_hangul) is None:
            kept.append(ln)
    return kept


def cap(lines: list[str], n: int, rng: random.Random) -> list[str]:
    """n>0 이면 최대 n개로 셔플 다운샘플. n<=0 이면 전체 유지."""
    if n and len(lines) > n:
        out = lines[:]
        rng.shuffle(out)
        return out[:n]
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description="최종 학습셋 믹스 재조정 빌더")
    ap.add_argument("--roleplay", default=_p("korean_role_playing", "step_03_normalized_filtered.jsonl"))
    ap.add_argument("--roleplay-max", type=int, default=20000, help="롤플레이 다운샘플 상한(0=전체)")
    ap.add_argument("--writing", default=_p("korean_writing_style", "step_02_normalized_filtered.jsonl"))
    ap.add_argument("--writing-max", type=int, default=8000, help="문체 다운샘플 상한(0=전체)")
    ap.add_argument(
        "--task",
        nargs="+",
        default=[
            _p("task_data", "step_01_quest.jsonl"),
            _p("task_data", "step_02_caption.jsonl"),
            _p("task_data", "step_03_reply.jsonl"),
            _p("task_data", "manual_train.jsonl"),
        ],
        help="서비스(task) 데이터 파일들",
    )
    ap.add_argument("--task-repeat", type=int, default=12, help="task 데이터 업샘플 배수")
    ap.add_argument("--min-hangul", type=float, default=0.5)
    ap.add_argument("--output", default=_p("final", "final_train_rebalanced.jsonl"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)

    print("베이스 정제 + 다운샘플 …", file=sys.stderr)
    roleplay_raw = load_jsonl(args.roleplay)
    roleplay = cap(filter_base(roleplay_raw, args.min_hangul), args.roleplay_max, rng)
    writing_raw = load_jsonl(args.writing)
    writing = cap(filter_base(writing_raw, args.min_hangul), args.writing_max, rng)

    print("task 로드 + 업샘플 …", file=sys.stderr)
    task: list[str] = []
    for path in args.task:
        task += load_jsonl(path)
    task_upsampled = task * max(1, args.task_repeat)

    combined = roleplay + writing + task_upsampled
    rng.shuffle(combined)

    if not args.report_only:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as out:
            out.write("\n".join(combined) + ("\n" if combined else ""))

    # ── 구성 리포트 ──
    total = len(combined) or 1
    print("\n── 최종 학습셋 구성 ──", file=sys.stderr)
    print(f"롤플레이(정제·캡)   : {len(roleplay):>7}  ({len(roleplay) * 100 // total}%)", file=sys.stderr)
    print(f"문체(정제·캡)       : {len(writing):>7}  ({len(writing) * 100 // total}%)", file=sys.stderr)
    print(
        f"task(원본 {len(task)} × {args.task_repeat}배) : {len(task_upsampled):>7}  "
        f"({len(task_upsampled) * 100 // total}%)  ← 서비스 말투 비중",
        file=sys.stderr,
    )
    print(f"합계                : {len(combined):>7}", file=sys.stderr)
    if args.report_only:
        print("(--report-only: 파일 안 만듦)", file=sys.stderr)
    else:
        print(f"출력: {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

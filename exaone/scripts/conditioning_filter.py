#!/usr/bin/env python3
"""ChatML 학습셋 전처리 필터 — 말투 누수(예: ~냥)와 비한국어를 정리한다.

배경
----
korean_role_playing 데이터(약 7.7만 대화)에서 assistant 가 "냥"을 쓰는 8,747건 중
95%(8,359건)는 system 프롬프트에 고양이/냥을 **선언하지 않았다**. 즉 "페르소나와
무관하게 ~냥 써라"를 학습시켜, 고양이가 아닌 캐릭터도 ~냥을 쓰게 만든다.
또 1% 정도는 assistant 에 중국어/일본어가 섞여 "이상한 언어"의 원인이 된다.

이 스크립트는 두 가지를 한 번에 정리한다.
  1) 비한국어 필터: assistant 에 중/일 문자가 섞이거나 한글 비율이 낮은 대화 제거
  2) 말투-조건 필터: assistant 가 특정 말투(~냥 등)를 쓰는데 system 이 그 말투(또는
     해당 캐릭터 종/외형)를 선언하지 않은 대화를 제거한다(= 조건 없는 말투 누수 제거)

원칙: "출력의 모든 말투 버릇은 입력(system)에 선언돼 있어야 한다" (train==serve).

사용법
------
    python conditioning_filter.py \
        --input  ../data/korean_role_playing/step_03_normalized_filtered.jsonl \
        --output ../data/korean_role_playing/step_04_conditioning_filtered.jsonl

    # 통계만 보고 파일은 안 만들기
    python conditioning_filter.py --input <in> --report-only

    # 통과한 대화를 최대 N개로 다운샘플(데이터 믹스 재조정용)
    python conditioning_filter.py --input <in> --output <out> --max-kept 20000 --seed 42

레코드 형식: 한 줄당 {"messages": [{"role": "system"|"user"|"assistant", "content": ...}, ...]}
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter

# ── 비한국어 판별 ──────────────────────────────────────────────────────────
# 중국어(CJK 통합 한자) + 일본어(히라가나/가타카나). 이게 있으면 번역체 원본일 확률이 높다.
_CJK_OTHER = re.compile(r"[一-鿿぀-ゟ゠-ヿ]")
_HANGUL = re.compile(r"[가-힣]")
# 한글 비율 계산 시 '글자'로 셀 대상(한글/라틴/CJK). 숫자·문장부호·공백은 제외.
_LETTER = re.compile(r"[가-힣A-Za-z一-鿿぀-ゟ゠-ヿ]")

# ── 말투 누수 규칙 ─────────────────────────────────────────────────────────
# tic: assistant 에서 탐지할 말투 표지(부분 문자열)
# allow: system 에 이 중 하나라도 있으면 "선언됨"으로 보고 통과
# 누수가 확인된 말투만 추가한다. (예: ~냥 = 고양이 전용)
SPEECH_TICS: list[dict[str, object]] = [
    {"tic": "냥", "allow": ["고양이", "냥", "냐옹", "야옹"]},
    # 필요 시 다른 누수 말투를 같은 형식으로 추가:
    # {"tic": "다냥", "allow": ["고양이", "냥"]},
]


def assistant_text(messages: list[dict]) -> str:
    return " ".join(m.get("content", "") for m in messages if m.get("role") == "assistant")


def system_text(messages: list[dict]) -> str:
    return " ".join(m.get("content", "") for m in messages if m.get("role") == "system")


def hangul_ratio(text: str) -> float:
    """글자(한글/라틴/CJK) 중 한글 음절 비율. 글자가 없으면 1.0 으로 본다(부호만 있는 경우)."""
    letters = _LETTER.findall(text)
    if not letters:
        return 1.0
    hangul = _HANGUL.findall(text)
    return len(hangul) / len(letters)


def reason_to_drop(messages: list[dict], min_hangul: float) -> str | None:
    """제거 사유를 반환한다. 통과면 None."""
    asst = assistant_text(messages)

    if _CJK_OTHER.search(asst):
        return "non_korean_cjk"
    if hangul_ratio(asst) < min_hangul:
        return "low_hangul"

    sysm = system_text(messages)
    for rule in SPEECH_TICS:
        tic = str(rule["tic"])
        allow = [str(a) for a in rule["allow"]]  # type: ignore[arg-type]
        if tic in asst and not any(a in sysm for a in allow):
            return f"unconditioned_tic:{tic}"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="ChatML 학습셋 말투-조건/한국어 필터")
    ap.add_argument("--input", required=True, help="입력 JSONL 경로")
    ap.add_argument("--output", help="출력 JSONL 경로(없으면 --report-only 처럼 동작)")
    ap.add_argument(
        "--min-hangul",
        type=float,
        default=0.5,
        help="assistant 한글 비율 최소값(이 미만이면 제거). 기본 0.5",
    )
    ap.add_argument(
        "--max-kept",
        type=int,
        default=0,
        help="통과 대화를 최대 N개로 다운샘플(0이면 전체 유지). 데이터 믹스 재조정용",
    )
    ap.add_argument("--seed", type=int, default=42, help="다운샘플 셔플 시드")
    ap.add_argument("--report-only", action="store_true", help="통계만 출력하고 파일은 안 만든다")
    args = ap.parse_args()

    write = args.output and not args.report_only
    kept: list[str] = []
    stats: Counter[str] = Counter()

    with open(args.input, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            stats["total"] += 1
            try:
                rec = json.loads(line)
                messages = rec["messages"]
            except (json.JSONDecodeError, KeyError, TypeError):
                stats["dropped_malformed"] += 1
                continue

            reason = reason_to_drop(messages, args.min_hangul)
            if reason is None:
                stats["kept_raw"] += 1
                kept.append(line)
            else:
                stats[f"dropped:{reason}"] += 1

    # 다운샘플(통과분에 한해)
    if args.max_kept and len(kept) > args.max_kept:
        random.Random(args.seed).shuffle(kept)
        stats["downsampled_removed"] = len(kept) - args.max_kept
        kept = kept[: args.max_kept]

    stats["kept_final"] = len(kept)

    if write:
        with open(args.output, "w", encoding="utf-8") as out:
            out.write("\n".join(kept) + ("\n" if kept else ""))

    # ── 리포트 ──
    total = stats["total"] or 1
    print(f"입력: {args.input}", file=sys.stderr)
    print(f"전체 대화           : {stats['total']}", file=sys.stderr)
    for key in sorted(k for k in stats if k.startswith("dropped")):
        n = stats[key]
        print(f"  제거 {key:<28}: {n:>7} ({n * 100 // total}%)", file=sys.stderr)
    if "downsampled_removed" in stats:
        print(f"  다운샘플 제거             : {stats['downsampled_removed']:>7}", file=sys.stderr)
    print(f"최종 유지           : {stats['kept_final']} ({stats['kept_final'] * 100 // total}%)", file=sys.stderr)
    if write:
        print(f"출력: {args.output}", file=sys.stderr)
    else:
        print("(--report-only 또는 --output 미지정: 파일 안 만듦)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

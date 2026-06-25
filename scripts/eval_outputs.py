#!/usr/bin/env python3
"""모델 생성물 정량 평가.

지표 두 갈래:
  (A) 행동 기반(이 서비스의 핵심): 비한국어율·말투누수율·이모지/영문 혼입·길이.
  (B) 참조 기반 F-스코어: chrF(문자 n-gram Fβ, 한국어 강점), ROUGE-L(LCS F1).
      ※ 일반 분류 F1 은 생성 태스크에 안 맞음(정답 라벨 없음). 참조 overlap 은
        정답이 여럿인 창작에선 점수가 낮게 나오니 '보조 지표'로 해석한다.

입력(JSONL): 한 줄당 { "id", "task", "output", (선택) "forbidden_tics", "reference" }
  - reference 가 레코드에 없으면 --ref 로 test_cases.jsonl 을 줘서 id 로 조인한다.

사용:
    python eval_outputs.py --input after.jsonl --label AFTER
    python eval_outputs.py --input after.jsonl --ref ../data/test_set/test_cases.jsonl --label AFTER
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict

_CJK = re.compile(r"[一-鿿぀-ヿ]")
_HANGUL = re.compile(r"[가-힣]")
_EMOJI = re.compile(r"[\U0001F000-\U0001FAFF☀-➿]")
_LATIN = re.compile(r"[A-Za-z]{2,}")


# ── 참조 기반 F-스코어 (순수 파이썬) ──
def _char_ngrams(s: str, n: int) -> Counter:
    s = s.strip()
    return Counter(s[i : i + n] for i in range(len(s) - n + 1)) if len(s) >= n else Counter()


def chrf(hyp: str, ref: str, max_n: int = 6, beta: float = 2.0) -> float:
    """문자 n-gram(1..6) Fβ 평균. 0~1. 한국어에 적합(형태소 robust)."""
    fs = []
    b2 = beta * beta
    for n in range(1, max_n + 1):
        h, r = _char_ngrams(hyp, n), _char_ngrams(ref, n)
        if not h or not r:
            continue
        overlap = sum((h & r).values())
        prec = overlap / sum(h.values())
        rec = overlap / sum(r.values())
        fs.append(0.0 if prec + rec == 0 else (1 + b2) * prec * rec / (b2 * prec + rec))
    return sum(fs) / len(fs) if fs else 0.0


def rouge_l(hyp: str, ref: str) -> float:
    """문자 단위 LCS 기반 F1. 0~1."""
    a, b = hyp.strip(), ref.strip()
    if not a or not b:
        return 0.0
    dp = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        prev = 0
        for j in range(1, len(b) + 1):
            tmp = dp[j]
            dp[j] = prev + 1 if a[i - 1] == b[j - 1] else max(dp[j], dp[j - 1])
            prev = tmp
    lcs = dp[len(b)]
    prec, rec = lcs / len(a), lcs / len(b)
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def evaluate(records: list[dict], ref_map: dict[str, str]) -> dict:
    agg: dict[str, list] = defaultdict(list)
    for r in records:
        out = (r.get("output") or "").strip()
        task = r.get("task", "all")
        ref = r.get("reference") or ref_map.get(r.get("id", ""), "")
        flags = {
            "non_korean": 1 if _CJK.search(out) else 0,
            "no_hangul": 1 if not _HANGUL.search(out) else 0,
            "emoji": 1 if _EMOJI.search(out) else 0,
            "latin": 1 if _LATIN.search(out) else 0,
            "len": len(out),
            "tic_leak": 1 if any(t in out for t in r.get("forbidden_tics", [])) else 0,
            "has_forbidden": 1 if r.get("forbidden_tics") else 0,
            "chrf": chrf(out, ref) if ref else None,
            "rougel": rouge_l(out, ref) if ref else None,
        }
        agg[task].append(flags)
        agg["__all__"].append(flags)
    return agg


def _row(name: str, items: list[dict]) -> str:
    n = len(items)
    if n == 0:
        return f"{name:<8} (없음)"
    pct = lambda k: f"{sum(i[k] for i in items) * 100 // n:>3}%"
    avglen = sum(i["len"] for i in items) // n
    leak_base = sum(i["has_forbidden"] for i in items)
    leak = sum(i["tic_leak"] for i in items)
    leak_str = f"{leak * 100 // leak_base:>3}% ({leak}/{leak_base})" if leak_base else "  —"
    chrfs = [i["chrf"] for i in items if i["chrf"] is not None]
    rls = [i["rougel"] for i in items if i["rougel"] is not None]
    ref_str = (
        f"chrF {sum(chrfs) / len(chrfs):.3f}  ROUGE-L {sum(rls) / len(rls):.3f}"
        if chrfs
        else "chrF/ROUGE-L (참조없음)"
    )
    return (
        f"{name:<8} n={n:<4} 비한국어 {pct('non_korean')}  이모지 {pct('emoji')}  "
        f"영문 {pct('latin')}  길이 {avglen:<4} 말투누수 {leak_str}  {ref_str}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="모델 생성물 정량 평가")
    ap.add_argument("--input", required=True, help="generations JSONL (id/task/output[/reference/forbidden_tics])")
    ap.add_argument("--ref", help="reference 조인용 test_cases.jsonl (id→reference)")
    ap.add_argument("--label", default="MODEL")
    args = ap.parse_args()

    ref_map: dict[str, str] = {}
    if args.ref:
        for line in open(args.ref, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                if d.get("reference"):
                    ref_map[d["id"]] = d["reference"]

    records = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]
    agg = evaluate(records, ref_map)

    print(f"\n══ [{args.label}] 정량 평가  ({len(records)}건) ══", file=sys.stderr)
    print(_row("전체", agg["__all__"]), file=sys.stderr)
    for task in sorted(t for t in agg if not t.startswith("__")):
        print("  " + _row(task, agg[task]), file=sys.stderr)
    print(
        "\n해설: 비한국어/이모지/영문 = 혼입률(↓좋음) · 말투누수 = 비-고양이 출력의 금지말투 등장률(↓좋음)\n"
        "      chrF/ROUGE-L = 참조와의 F-스코어(↑좋음, 단 창작은 정답 다양성으로 낮게 나옴 — 보조지표).",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

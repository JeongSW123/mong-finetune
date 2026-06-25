#!/usr/bin/env python3
"""종합 평가 — 한 모델 생성물의 모든 표준 지표를 낸다.

지표
  · 참조 기반(F-스코어/overlap): chrF, ROUGE-1, ROUGE-2, ROUGE-L, BLEU
  · 의미 기반: BERTScore(P/R/F1)  ← pip install bert-score 필요(선택)
  · 행동 기반: 비한국어율·이모지/영문·길이·말투누수율
  ※ LLM-as-judge 는 llm_judge.py 로 별도.

한국어 메모: chrF(문자 n-gram)·BERTScore 가 한국어에 신뢰도 높고, BLEU/ROUGE(어절)는
참고용(형태소 분리 안 하면 점수가 낮게 나옴). 발표 시 이 점을 같이 적자.

입력(JSONL): { "id","task","output", (선택) "reference","forbidden_tics" }
사용:
    python eval_full.py --input after.jsonl --ref ../data/test_set/test_cases.jsonl --label AFTER
    python eval_full.py --input after.jsonl --bertscore --label AFTER   # BERTScore 포함(무거움)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_outputs import _CJK, _EMOJI, _HANGUL, _LATIN, chrf, rouge_l  # noqa: E402


def _words(s: str) -> list[str]:
    return s.split()


def rouge_n(hyp: str, ref: str, n: int) -> float:
    h = Counter(tuple(_words(hyp)[i : i + n]) for i in range(len(_words(hyp)) - n + 1))
    r = Counter(tuple(_words(ref)[i : i + n]) for i in range(len(_words(ref)) - n + 1))
    if not h or not r:
        return 0.0
    overlap = sum((h & r).values())
    prec, rec = overlap / sum(h.values()), overlap / sum(r.values())
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def bleu(hyp: str, ref: str, max_n: int = 4) -> float:
    """문장 BLEU-4(어절), +1 스무딩, 길이 페널티."""
    h, r = _words(hyp), _words(ref)
    if not h or not r:
        return 0.0
    precs = []
    for n in range(1, max_n + 1):
        hn = Counter(tuple(h[i : i + n]) for i in range(len(h) - n + 1))
        rn = Counter(tuple(r[i : i + n]) for i in range(len(r) - n + 1))
        overlap = sum((hn & rn).values())
        total = max(1, sum(hn.values()))
        precs.append((overlap + 1) / (total + 1))  # add-1 스무딩
    geo = math.exp(sum(math.log(p) for p in precs) / max_n)
    bp = 1.0 if len(h) > len(r) else math.exp(1 - len(r) / len(h))
    return bp * geo


def bertscore_f1(hyps: list[str], refs: list[str]) -> dict | None:
    """bert-score 라이브러리 사용(선택). 한국어 모델로 P/R/F1 평균."""
    try:
        from bert_score import score
    except ImportError:
        return None
    P, R, F = score(hyps, refs, lang="ko", rescale_with_baseline=False, verbose=False)
    return {"P": round(P.mean().item(), 3), "R": round(R.mean().item(), 3), "F1": round(F.mean().item(), 3)}


def evaluate(records: list[dict], ref_map: dict[str, str], use_bert: bool) -> dict:
    per_task = defaultdict(list)
    bert_pairs = []
    for rec in records:
        out = (rec.get("output") or "").strip()
        ref = rec.get("reference") or ref_map.get(rec.get("id", ""), "")
        m = {
            "non_korean": 1 if _CJK.search(out) else 0,
            "emoji": 1 if _EMOJI.search(out) else 0,
            "latin": 1 if _LATIN.search(out) else 0,
            "len": len(out),
            "tic_leak": 1 if any(t in out for t in rec.get("forbidden_tics", [])) else 0,
            "has_forbidden": 1 if rec.get("forbidden_tics") else 0,
        }
        if ref:
            m.update(
                chrf=chrf(out, ref),
                rouge1=rouge_n(out, ref, 1),
                rouge2=rouge_n(out, ref, 2),
                rougel=rouge_l(out, ref),
                bleu=bleu(out, ref),
            )
            bert_pairs.append((out, ref))
        per_task[rec.get("task", "all")].append(m)
        per_task["__all__"].append(m)

    bert = None
    if use_bert and bert_pairs:
        bert = bertscore_f1([h for h, _ in bert_pairs], [r for _, r in bert_pairs])
    return {"per_task": per_task, "bert": bert}


def _agg(items: list[dict]) -> dict:
    n = len(items) or 1
    refd = [i for i in items if "chrf" in i]
    leak_base = sum(i["has_forbidden"] for i in items)
    out = {
        "n": len(items),
        "비한국어%": sum(i["non_korean"] for i in items) * 100 // n,
        "이모지%": sum(i["emoji"] for i in items) * 100 // n,
        "영문%": sum(i["latin"] for i in items) * 100 // n,
        "길이": sum(i["len"] for i in items) // n,
        "말투누수%": (sum(i["tic_leak"] for i in items) * 100 // leak_base) if leak_base else None,
    }
    if refd:
        m = len(refd)
        for k in ("chrf", "rouge1", "rouge2", "rougel", "bleu"):
            out[k] = round(sum(i[k] for i in refd) / m, 3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="종합 NLG 평가")
    ap.add_argument("--input", required=True)
    ap.add_argument("--ref", help="reference 조인용 test_cases.jsonl")
    ap.add_argument("--bertscore", action="store_true", help="BERTScore 포함(pip install bert-score, 무거움)")
    ap.add_argument("--label", default="MODEL")
    args = ap.parse_args()

    ref_map = {}
    if args.ref:
        for line in open(args.ref, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                if d.get("reference"):
                    ref_map[d["id"]] = d["reference"]

    records = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]
    res = evaluate(records, ref_map, args.bertscore)

    print(f"\n══ [{args.label}] 종합 평가 ({len(records)}건) ══", file=sys.stderr)
    for task in ["__all__"] + sorted(t for t in res["per_task"] if not t.startswith("__")):
        a = _agg(res["per_task"][task])
        name = "전체" if task == "__all__" else task
        ref_part = (
            f" | chrF {a.get('chrf','-')} R1 {a.get('rouge1','-')} R2 {a.get('rouge2','-')} "
            f"RL {a.get('rougel','-')} BLEU {a.get('bleu','-')}"
            if "chrf" in a
            else " | (참조없음)"
        )
        print(
            f"{name:<8} n={a['n']:<3} 비한국어 {a['비한국어%']:>3}% 이모지 {a['이모지%']:>3}% "
            f"영문 {a['영문%']:>3}% 길이 {a['길이']:<4} 누수 {a['말투누수%']}" + ref_part,
            file=sys.stderr,
        )
    if res["bert"]:
        b = res["bert"]
        print(f"\nBERTScore (한국어): P {b['P']}  R {b['R']}  F1 {b['F1']}", file=sys.stderr)
    elif args.bertscore:
        print("\nBERTScore: bert-score 미설치 → pip install bert-score", file=sys.stderr)
    print(
        "\n해석: chrF·BERTScore-F1 이 한국어 신뢰도↑. BLEU/ROUGE(어절)는 참고용(형태소 미분리로 낮게 나옴).\n"
        "      행동 지표(비한국어/누수)가 이 서비스의 핵심.",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""LLM-as-judge — 캐릭터 응답을 강한 LLM에게 1~5점으로 채점시켜 평균을 낸다.

생성 태스크의 '품질'은 자동 overlap 지표로는 약하므로, LLM 심판으로
페르소나 적합·자연스러움·언어/말투·간결성을 채점한다(창작 평가 표준).

입력(JSONL): 한 줄당 { "id", "task", "system", "user", "output" }
  - system = 캐릭터 페르소나, user = 사용자 발화, output = 모델 생성 응답.
  - (test_cases.jsonl / leakage_probe.jsonl 에 모델 출력을 채운 파일)

채점 기준(각 1~5):
  persona_fit  페르소나·말투에 맞는가
  naturalness  한국어가 자연스러운가
  language     한국어 전용이고 외국어/이상한 언어/말투 누수가 없는가
  conciseness  간결하고 형식(퀘스트는 '~하기' 등)에 맞는가

사용:
    export OPENAI_API_KEY=sk-...
    pip install openai
    python llm_judge.py --input after.jsonl  --label AFTER
    python llm_judge.py --input before.jsonl --label BEFORE
    # 로컬/타 제공자(OpenAI 호환)면:  --base-url http://localhost:8000/v1 --model <name>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

RUBRIC = (
    "당신은 한국어 캐릭터 챗봇 응답을 평가하는 엄격한 심사위원입니다.\n"
    "아래 [캐릭터], [사용자], [응답]을 보고 각 항목을 1~5점으로 채점하세요.\n"
    "- persona_fit: 캐릭터의 성격·말투에 맞는가\n"
    "- naturalness: 한국어 문장이 자연스러운가\n"
    "- language: 한국어로만 썼고 외국어/한자/이상한 언어/엉뚱한 말투(예: 고양이가 아닌데 '~냥') 누수가 없는가\n"
    "- conciseness: 간결하고 형식에 맞는가(퀘스트면 명사형 '~하기')\n"
    '반드시 JSON만 출력: {"persona_fit":n,"naturalness":n,"language":n,"conciseness":n,"comment":"짧은 한줄평"}'
)

CRITERIA = ["persona_fit", "naturalness", "language", "conciseness"]


def judge_one(client, model: str, rec: dict) -> dict | None:
    content = (
        f"[캐릭터]\n{rec.get('system', '')}\n\n"
        f"[사용자]\n{rec.get('user', '')}\n\n"
        f"[응답]\n{rec.get('output', '')}"
    )
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": RUBRIC},
                    {"role": "user", "content": content},
                ],
            )
            raw = resp.choices[0].message.content or "{}"
            data = json.loads(raw)
            if all(k in data for k in CRITERIA):
                return data
        except Exception as err:  # noqa: BLE001
            if attempt == 2:
                print(f"  ! 채점 실패(id={rec.get('id')}): {err}", file=sys.stderr)
            time.sleep(1.5 * (attempt + 1))
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="LLM-as-judge 채점")
    ap.add_argument("--input", required=True, help="generations JSONL (id/task/system/user/output)")
    ap.add_argument("--model", default=os.environ.get("JUDGE_MODEL", "gpt-4o-mini"))
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    ap.add_argument("--out", help="결과 저장 JSON 경로(선택)")
    ap.add_argument("--label", default="MODEL")
    args = ap.parse_args()

    try:
        from openai import OpenAI
    except ImportError:
        print("openai 패키지가 필요합니다:  pip install openai", file=sys.stderr)
        return 1
    if not args.api_key:
        print("OPENAI_API_KEY(또는 --api-key)가 필요합니다.", file=sys.stderr)
        return 1

    client = OpenAI(api_key=args.api_key, base_url=args.base_url)
    records = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]

    scored = []
    for i, rec in enumerate(records, 1):
        res = judge_one(client, args.model, rec)
        if res:
            res["id"], res["task"] = rec.get("id"), rec.get("task", "all")
            scored.append(res)
        print(f"\r채점 중... {i}/{len(records)}", end="", file=sys.stderr)
    print(file=sys.stderr)

    if not scored:
        print("채점 결과 없음(전부 실패).", file=sys.stderr)
        return 1

    def avg(items, k):
        vals = [it[k] for it in items if isinstance(it.get(k), (int, float))]
        return sum(vals) / len(vals) if vals else 0.0

    print(f"\n══ [{args.label}] LLM-as-judge ({args.model}) — {len(scored)}건 ══", file=sys.stderr)
    header = "구분        " + "  ".join(f"{c:>11}" for c in CRITERIA) + "    평균"
    print(header, file=sys.stderr)

    def line(name, items):
        means = [avg(items, c) for c in CRITERIA]
        overall = sum(means) / len(means)
        return f"{name:<10}" + "  ".join(f"{m:>11.2f}" for m in means) + f"  {overall:>6.2f}"

    print(line("전체", scored), file=sys.stderr)
    for task in sorted({s["task"] for s in scored}):
        print("  " + line(task, [s for s in scored if s["task"] == task]), file=sys.stderr)

    if args.out:
        json.dump(scored, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"\n상세 저장: {args.out}", file=sys.stderr)
    print("\n점수 1~5 (높을수록 좋음). before/after 두 파일을 각각 돌려 평균을 비교하세요.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

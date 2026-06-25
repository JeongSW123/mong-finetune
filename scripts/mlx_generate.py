#!/usr/bin/env python3
"""MLX(애플 실리콘)로 파인튜닝 모델 생성물 만들기 — 맥에서 평가용 출력 생산.

Unsloth(CUDA) 없이 M-칩에서 7B를 4bit로 추론한다.
입력:
  data/test_set/test_cases.jsonl   { id, task, messages(ChatML), reference }
  data/test_set/leakage_probe.jsonl{ id, task, system, user, forbidden_tics }
출력(eval/):
  <label>_test_cases.jsonl  { id, task, output, reference }       ← chrF/ROUGE/BLEU/BERTScore용
  <label>_probe.jsonl       { id, task, system, user, output, forbidden_tics } ← 말투누수/LLM-judge용

사용:
  python scripts/mlx_generate.py --model <mlx_model_path> --label after
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def build_sampler(temp: float):
    try:
        from mlx_lm.sample_utils import make_sampler

        return make_sampler(temp=temp)
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="MLX 모델 경로(변환 결과 폴더)")
    ap.add_argument("--label", default="after")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--temp", type=float, default=0.7)
    args = ap.parse_args()

    from mlx_lm import generate, load

    print(f"모델 로드: {args.model}", file=sys.stderr)
    model, tok = load(args.model)
    sampler = build_sampler(args.temp)

    def gen(messages: list[dict]) -> str:
        prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        kw = {"max_tokens": args.max_tokens, "verbose": False}
        if sampler is not None:
            kw["sampler"] = sampler
        try:
            text = generate(model, tok, prompt=prompt, **kw)
        except TypeError:
            # 구버전 시그니처 폴백(temp 인자)
            text = generate(model, tok, prompt=prompt, max_tokens=args.max_tokens, temp=args.temp, verbose=False)
        return text.strip()

    # 1) test_cases — 참조 기반 지표용
    tc = [json.loads(l) for l in open(ROOT / "data/test_set/test_cases.jsonl", encoding="utf-8") if l.strip()]
    out_tc = []
    for i, c in enumerate(tc, 1):
        output = gen(c["messages"])
        out_tc.append({"id": c["id"], "task": c["task"], "output": output, "reference": c.get("reference", "")})
        print(f"\r[test_cases] {i}/{len(tc)}", end="", file=sys.stderr)
    print(file=sys.stderr)
    p1 = ROOT / "eval" / f"{args.label}_test_cases.jsonl"
    p1.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_tc) + "\n", encoding="utf-8")
    print(f"저장: {p1}", file=sys.stderr)

    # 2) leakage_probe — 말투누수/LLM-judge용
    pb = [json.loads(l) for l in open(ROOT / "data/test_set/leakage_probe.jsonl", encoding="utf-8") if l.strip()]
    out_pb = []
    for i, c in enumerate(pb, 1):
        messages = [{"role": "system", "content": c["system"]}, {"role": "user", "content": c["user"]}]
        output = gen(messages)
        out_pb.append(
            {
                "id": c["id"],
                "task": c["task"],
                "system": c["system"],
                "user": c["user"],
                "output": output,
                "forbidden_tics": c.get("forbidden_tics", []),
            }
        )
        print(f"\r[probe] {i}/{len(pb)}", end="", file=sys.stderr)
    print(file=sys.stderr)
    p2 = ROOT / "eval" / f"{args.label}_probe.jsonl"
    p2.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_pb) + "\n", encoding="utf-8")
    print(f"저장: {p2}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

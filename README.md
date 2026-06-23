# 몽글마을 파인튜닝

Qwen2.5 기반 LLM 파인튜닝 작업 레포 (quest / persona / reply 등 서비스 말투 학습).

## 구조

```
scripts/      데이터 전처리·조립 스크립트
notebooks/    전처리·학습·평가 노트북
data/         학습 데이터 (대용량 원본은 git 제외 — .gitignore 참고)
workspace/    모델·체크포인트 (git 제외, 약 15GB)
```

> ⚠️ 대용량 데이터(`data/korean_role_playing/`, `data/final/` 등)와 `workspace/`는
> GitHub 100MB 제한으로 git 에 넣지 않는다. **별도 전송하거나 아래 스크립트로 재생성**한다.

## 데이터 파이프라인 (요약)

서비스용 task 데이터(quest/caption/reply/manual)는 수백 건인데 베이스(롤플레이 77k +
문체 29k)가 압도해, 모델이 서비스 말투를 못 배우고 `~냥` 같은 말투가 페르소나와
무관하게 누수된다. 아래 두 스크립트로 정제·리밸런싱한다.

### 1) 말투 누수 · 비한국어 필터
```bash
cd scripts
python3 conditioning_filter.py \
  --input ../data/korean_role_playing/step_03_normalized_filtered.jsonl --report-only
```
- assistant 가 특정 말투(예: `~냥`)를 쓰는데 system 이 그걸 선언 안 한 대화 제거
- 중/일 문자 포함·한글 비율 낮은 대화 제거

### 2) 최종 학습셋 조립 (필터 + 다운샘플 + task 업샘플)
```bash
cd scripts
python3 build_final_train.py
# → ../data/final/final_train_rebalanced.jsonl
```
서비스(task) 데이터 비중을 약 0.5% → 12% 로 끌어올린다.

## 학습 (요약)

RTX 3070 Ti(8GB)에서 Unsloth QLoRA(4bit, r=8, seq 1024, batch1+accum16,
adamw_8bit, packing, 1~2 epoch). 자세한 설정은 `notebooks/04_finetune_qwen2.5_7b.ipynb`.

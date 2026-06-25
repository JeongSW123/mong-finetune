# EXAONE 파인튜닝 작업공간 (RTX 4090 24GB 기준)

기존 Qwen2.5-7B 파인튜닝을 **LGAI EXAONE-3.5-7.8B-Instruct** 베이스로 다시 시작하는 작업공간.
톤(Stage1)부터 새로 학습한다. 베이스와 채팅 템플릿만 다르고, 데이터·LoRA 설정·평가 로직은 기존과 동일.
노트북은 **실행 순서대로 00~06** 으로 번호가 매겨져 있다.

---

## ⚠️ 시작 전 필수 확인

1. **라이선스** — EXAONE 은 비상업/연구 라이선스일 수 있다. **상업 배포 전 반드시 확인.** 안 되면 SOLAR·Kanana 등 상업 친화 한국어 모델 검토.
2. **채팅 템플릿 마커** — EXAONE 은 Qwen 의 `<|im_start|>` 가 아니라 `[|user|]`/`[|assistant|]` 형식이다. `01` STEP 4 출력에서 **실제 형식을 눈으로 확인**하고 STEP 5 `train_on_responses_only` 마커가 맞는지 점검(틀리면 손실 마스킹이 어긋나 학습이 망가짐).
3. **Unsloth 지원** — `unsloth/EXAONE-3.5-7.8B-Instruct` 로드 실패 시, 원본 `LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct` + `trust_remote_code=True` 로 폴백.

---

## 폴더 구성

```
exaone/
├── notebooks/
│   ├── 00_data_prep.ipynb                ← (선택) 데이터 통합. final_train.jsonl 이미 제공돼 보통 생략
│   ├── 01_finetune_tone.ipynb            ← Stage1 톤 학습 (EXAONE 베이스, 4090)
│   ├── 02_finetune_task.ipynb            ← Stage2 태스크 학습 (톤 어댑터 이어서)
│   ├── 03_upload_to_hf.ipynb             ← HF 업로드 (레포 exaone-3.5-7.8b-mongle-*)
│   ├── 04_eval_3way.ipynb                ← 3단 비교 평가 (Base/톤/태스크)
│   ├── 05_eval_quest_failrate.ipynb      ← 퀘스트 실서비스 발생률
│   └── 06_eval_caption_reply_failrate.ipynb ← 캡션·답글 실서비스 발생률
├── scripts/                              ← 평가·데이터 도구(베이스 무관, 그대로 사용)
├── data/
│   ├── final_train.jsonl                 ← 톤 학습 데이터(240M)
│   ├── task_data/step_04_task_train.jsonl← 태스크 학습 데이터(156K)
│   └── test_set/                         ← test_cases.jsonl, leakage_probe.jsonl
└── requirements-eval.txt
```

---

## 업로드 — `exaone/` 폴더를 통째로 `/workspace/exaone/` 에

모든 노트북이 데이터를 **`/workspace/exaone/data/...`** 기준으로 찾도록 맞춰져 있다.
따라서 **이 `exaone` 폴더를 통째로 `/workspace/` 아래에 올리기만** 하면 된다(개별 파일 복사 불필요).

```
/workspace/exaone/        ← 이 폴더 통째로 업로드
├── notebooks/  scripts/  data/  README.md  requirements-eval.txt
```
- 데이터: `/workspace/exaone/data/final_train.jsonl`, `.../task_data/...`, `.../test_set/...` (노트북이 이 경로로 읽음)
- 산출물: `/workspace/output/exaone-3.5-7.8b-monggeul/` (코드와 분리 — 재업로드해도 안 지워짐)

### 폴더 통째로 올리는 방법 (택1)

**🅐 runpodctl (가장 간단, SSH 불필요)** — 로컬에 `runpodctl` 설치 후
```bash
# 로컬(맥)에서: exaone 폴더를 압축해 전송
cd "/Users/m/Desktop/최종프로젝트/git_PJ/fine-tuning"
tar czf exaone.tgz exaone
runpodctl send exaone.tgz          # → 출력되는 코드(예: 1234-word-word-word) 복사

# RunPod 웹터미널에서: 받기 + 압축 해제
cd /workspace
runpodctl receive <복사한_코드>
tar xzf exaone.tgz                 # → /workspace/exaone/ 생성
```

**🅑 git (레포에 올려둔 경우)** — RunPod 웹터미널에서
```bash
cd /workspace
git clone <레포URL> && mv <레포>/fine-tuning/exaone /workspace/exaone
# 또는 sparse-checkout 으로 exaone 만
```

**🅒 SCP/SSH (RunPod 에서 SSH 켠 경우)** — Pod 의 Connect → SSH 정보(host/port/key) 확인 후 로컬에서
```bash
# data 가 커서(240M+) 시간 걸림. -P 는 포트.
scp -P <포트> -i ~/.ssh/<키> -r \
  "/Users/m/Desktop/최종프로젝트/git_PJ/fine-tuning/exaone" \
  root@<host>:/workspace/
```
> SSH 쓰려면 Pod 생성 시 SSH 활성화 + 공개키 등록이 필요. **runpodctl(🅐)이 그 설정 없이 제일 쉽다.**

**🅓 Jupyter 드래그앤드롭** — 폴더 단위 업로드가 안 되는 버전이 많아 **비추**(파일이 흩어짐). 폴더는 🅐 권장.

> 데이터 240MB+ 라 🅐(tar+runpodctl)가 빠르고 안전하다.

---

## 실행 순서 (RTX 4090)

0. **`exaone` 폴더 통째 업로드**(위 방법) → 아래 노트북들을 `/workspace/exaone/notebooks/` 에서 실행
1. **`01_finetune_tone.ipynb`** 실행
   - STEP 4 출력에서 `[|user|]`/`[|assistant|]` 형식 확인 → STEP 5 마커 점검
   - 산출물: `/workspace/output/exaone-3.5-7.8b-monggeul/lora_adapter`
2. **`02_finetune_task.ipynb`** 실행
   - 시작점 = 01의 톤 어댑터(`PREV_ADAPTER_PATH`)
   - 산출물: `.../lora_adapter_task`
3. **`03_upload_to_hf.ipynb`** — 어댑터를 HF 에 업로드 (`<user>/exaone-3.5-7.8b-mongle-village` 등)
   - ※ 기본은 톤 어댑터 1개 업로드. 태스크별(quest/feed/reply)도 올리려면 `ADAPTER_PATH`·`REPO_NAME` 바꿔 반복 실행
4. **`04`~`06` 평가** 실행 (데이터는 이미 폴더에 포함됨)
   - EXAONE 어댑터가 HF 에 올라간 뒤라야 다운로드·평가 가능
   - 결과(누수율·LLM-judge naturalness/context_sense·Perplexity)를 기존 Qwen 결과와 비교

---

## base 모델 — 학습용과 평가용이 다름 (주의)
- **학습(01·02, Unsloth)**: `unsloth/EXAONE-3.5-7.8B-Instruct` — Unsloth 사전양자화판(QLoRA 최적).
- **평가(04·05·06, transformers)**: `LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct` + `trust_remote_code=True` — PeftModel 머지·로드용 원본(평가 노트북에 이미 반영됨).

## HF 레포 매핑 (Qwen → EXAONE, username `deeps1eep`)
| 어댑터 | Qwen(기존) | EXAONE(신규) |
|---|---|---|
| 톤(Stage1) | `qwen2.5-7b-mongle-village` | `exaone-3.5-7.8b-mongle-village` |
| 퀘스트 | `qwen2.5-7b-mongle-quest` | `exaone-3.5-7.8b-mongle-quest` |
| 피드 | `qwen2.5-7b-mongle-feed` | `exaone-3.5-7.8b-mongle-feed` |
| 답글 | `qwen2.5-7b-mongle-reply` | `exaone-3.5-7.8b-mongle-reply` |

## GPU 설정 (4090 24GB)
- 01 톤: `BATCH_SIZE=2 × GRAD_ACCUM=8` (유효 16), `MAX_SEQ_LENGTH=1024`
- 02 태스크: `BATCH_SIZE=2 × GRAD_ACCUM=4` (유효 8)
- 평가: 모델 1개씩 4bit 로드(메모리 해제 포함) — 24GB 안에서 동작

## 체크리스트 (Qwen → EXAONE)
- [x] `MODEL_NAME`(01) → `unsloth/EXAONE-3.5-7.8B-Instruct`
- [x] `OUTPUT_DIR` → `.../exaone-3.5-7.8b-monggeul`
- [x] `train_on_responses_only` 마커 → `[|user|]` / `[|assistant|]` ※ 실제 출력으로 **재검증 필요**
- [x] 평가 노트북 HF 레포(base+어댑터) → EXAONE 레포 + `trust_remote_code=True`
- [x] 데이터(final_train·task_data·test_set) 복제 완료
- [ ] (학습 시) Unsloth 가 EXAONE 미지원이면 `LGAI-EXAONE/...` 폴백

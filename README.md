# llm-data-provenance

어떤 causal LM이 특정 데이터셋으로 학습됐는지 **통계적으로** 추정하는 스크립트예요.

샘플 하나하나를 "학습했다/안 했다"로 판정하지 않아요. 대신 **의심 세트(suspect)** 와 **대조 세트(control)** 의 점수 분포를 비교해요. 대형 사전학습 모델에 샘플 단위 membership inference를 적용하면 정확도가 거의 랜덤 수준이라는 보고가 있어서(Duan et al. 2024), 데이터셋 단위로 판단해요(dataset inference, Maini et al. 2024).

## 측정 항목

모든 점수는 **높을수록 학습했을 가능성이 크다**는 방향으로 맞춰 두었어요.

| metric | 내용 |
|---|---|
| `loss` | 평균 token log-prob(= -loss) |
| `zlib` | log-perplexity를 zlib 압축 길이로 나눈 값. 원래 쉬운 텍스트인 효과를 보정해요 (Carlini et al. 2021) |
| `min_k` | log-prob가 가장 낮은 하위 k% 토큰의 평균 (Min-K% Prob, Shi et al. 2023) |
| `min_k_pp` | 위치마다 모델 분포의 평균·표준편차로 표준화한 Min-K% (Min-K%++, Zhang et al. 2024) |
| `verbatim` | 앞 N토큰을 주고 greedy로 생성한 결과가 실제 뒤 N토큰과 얼마나 같은지. `*_exact`는 완전히 재현한 비율 |
| `fsd` | control의 절반으로 잠깐 LoRA 파인튜닝한 뒤 loss가 얼마나 떨어졌는지. 본 적 없는 텍스트는 크게 떨어지고, 본 텍스트는 적게 떨어져요 (FSD, Zhang et al. 2024) |

metric마다 단측 Mann-Whitney U 검정을 해서 `AUC`(= P(suspect 점수 > control 점수))와 `p-value`를 출력해요.

## 사용법

```bash
uv sync                     # FSD까지 쓰려면: uv sync --extra fsd
uv run python provenance.py \
  --model EleutherAI/pythia-160m \
  --suspect suspect.jsonl \
  --control control.jsonl \
  --finetune-steps 200 \
  --out result.json
```

입력 형식은 `.txt`(한 줄에 텍스트 하나) 또는 `.jsonl`(`{"text": ...}`)이에요. `--help`에서 나머지 옵션을 볼 수 있어요.

## 결과 해석: control set이 전부예요

- control은 **suspect와 출처·문체·주제·길이가 같고, 학습에 들어가지 않은 게 확실한** 텍스트여야 해요. 모델 cutoff 이후에 나온 같은 출처의 글이나 직접 떼어둔 split을 쓰면 돼요.
- 분포가 다르면(예: 옛날 위키 vs 최신 뉴스) 학습 여부와 상관없이 AUC가 높게 나와요. 이 경우 잡히는 건 학습 여부가 아니라 분포 차이예요.
- `--finetune-steps`를 켜면 control의 **앞쪽 절반**은 파인튜닝에만 쓰고 점수 계산에서는 빠져요. 그래서 control을 넉넉하게 준비해야 해요.
- AUC가 0.5 근처라고 해서 "학습 안 했다"는 증명이 되지는 않아요. 사전학습에서 한 번만 본 데이터는 흔적이 약해요.
- `verbatim_exact`이 control보다 확실히 높으면 꽤 강한 증거예요.
- logprob를 주지 않는 API 모델에는 쓸 수 없어요. open weight 모델(HF transformers로 로드되는 모델)이 대상이에요.

## 테스트

```bash
uv run pytest -q
```

모델 없이 점수 계산식과 검정 방향만 확인해요.

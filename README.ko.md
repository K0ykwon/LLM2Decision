# LLM2Decision

[English](README.md) · [선택 원리](docs/method.md) · [실험 재현](experiments/README.md) · [CPU 실행기](runtime/README.md)

**LLM을 중간층에서 잘라 이진 판단, 후보 채점, 선택과 순위 결정에 쓰는 모델로 변환한다.** 다국어 차행렬과 기울기 유사도로 절단 깊이를 한 번 선택한다. 원본을 그대로 두고, 선택한 층까지의 백본과 이진 판독기를 별도로 저장한다. 추론할 때는 원본 가중치와 토큰 생성 과정이 필요 없다.

[6개 모델의 실험 결과](experiments/transfer/) · [후보 선택](docs/candidates.md) · [GPU 보정](docs/streaming.md) · [Hub 저장](docs/hub.md)

새 영어 문항 288개에서 Qwen2.5-Instruct 세 크기의 평균 정확도는 자동 선택 80.79%, 원본 한 토큰 80.21%, 75% 고정 80.56%였다. 자동 선택은 75% 고정보다 1~3개 층을 더 줄였다. 두 방법의 정확도 차이는 +0.23%p로 95% 구간에 0이 포함된다(−1.62~+2.08%p). GPT-2, Pythia와 SmolLM2는 변환 후에도 우연 수준에 머물렀다.

CPU 4스레드에서 실행 순서를 바꿔 가며 측정했을 때 Qwen 세 모델은 총 27건 중 26건에서 원본보다 빨랐다. 중앙값 기준 속도는 1.62~1.69배였고 별도 프로세스로 측정한 최대 상주 메모리는 34~40% 줄었다. 모델당 시간 측정은 9건이므로 [두 차례의 측정값과 한계](experiments/transfer/BENCHMARK.md)를 함께 확인하는 것이 좋다.

## 모델 변환

Python 3.10 이상에서 설치한다. 배포 패키지 이름은 `llm2decision-depth`다. PyPI에 같은 모듈 이름을 쓰는 별도 프로젝트가 있으므로 새 가상환경을 권장한다.

공개된 [v0.3.0](https://github.com/K0ykwon/LLM2Decision/releases/tag/v0.3.0) 패키지를 바로 설치할 수 있다.

```bash
python -m pip install "llm2decision-depth[convert] @ https://github.com/K0ykwon/LLM2Decision/releases/download/v0.3.0/llm2decision_depth-0.3.0-py3-none-any.whl"
```

실험을 재현하거나 코드를 수정하려면 저장소에서 설치한다.

```bash
git clone https://github.com/K0ykwon/LLM2Decision.git
cd LLM2Decision
python -m venv .venv
source .venv/bin/activate
python -m pip install '.[convert]'
```

이미 불러온 Transformers 모델과 토크나이저를 그대로 넘길 수 있다.

```python
from llm2decision import convert, DecisionModel

decision = convert(model, tokenizer, output_dir="compact")
print(decision.depth, decision.total_layers, decision.num_parameters)
print(decision("고래는 포유류인가요?", lang="ko")["answer"])
decision.close()

# 원본 모델 없이 다른 프로세스에서 다시 열기
loaded = DecisionModel.from_pretrained("compact")
print(loaded("서울은 대한민국의 수도인가요?", lang="ko"))
print(loaded.choose("어느 도시가 일본에 있나요?", ["도쿄", "리마", "로마"], lang="ko"))
```

Hugging Face 모델 ID나 로컬 체크포인트 경로를 첫 인자로 넘기면 토크나이저도 함께 불러온다. 출력 위치는 새 디렉터리여야 한다. `output_dir`을 생략하면 임시 저장하며 `decision.save_pretrained("my-model")`로 보관할 수 있다.

모델 ID만으로 실행하려면 아래처럼 쓴다. [실제 가중치 변환 기록](docs/conversion.md#real-checkpoints)에 모델별 리비전과 선택 결과를 정리했다.

```bash
llm2decision convert openai-community/gpt2 --out compact
llm2decision predict compact '고래는 포유류인가요?' --lang ko --json
```

모델명이나 파라미터 수로 지원 여부를 정하지 않는다. 백본에서 블록 묶음을 자동으로 찾고, 후보가 여럿이면 `model.base_model` 기준으로 `block_path="decoder.layers"`처럼 지정할 수 있다. 자동 선택에는 미분 가능한 다음 토큰 점수와 순서대로 한 번씩 실행되는 디코더 블록이 필요하다. 저장한 백본은 `AutoModel`로 다시 열 수 있어야 한다. [변환 조건과 실제 확인한 모델](docs/conversion.md)을 참고한다.

분기점을 찾지 못하면 이유를 알리고 저장을 중단한다. `depth=k` 또는 `--depth k`를 직접 지정하면 처음 *k*개 블록만 실행해 판독기를 계산한다. 이때 기울기를 구하지 않으며 결과에 `selection="manual"`을 기록한다.

## 후보 선택과 배포

| 작업 | 사용법 |
| --- | --- |
| 이진 판단 | `decision.binary(question)` |
| 후보 한 개의 점수 | `decision.score(question, candidate)` |
| 1순위 선택 | `decision.choose(question, candidates)` |
| 전체 순위 | `decision.rank(question, candidates)` |

각 후보를 한 번씩 검증한다. 후보 수는 가변이고 과제별 추가 학습은 없다. 점수는 확률로 보정되지 않았다. [후보별 점수와 20문항 실험](docs/candidates.md)에서 실제 결과를 볼 수 있다.

- [GPU 보정과 블록별 스트리밍](docs/streaming.md)에서 `--device cuda:0,cuda:1 --stream` 사용법과 메모리 조건을 확인할 수 있다. 추론은 CPU에서 실행한다.
- [Hugging Face Hub](docs/hub.md)에 변환한 모델을 저장하고 내려받을 수 있다. 새 저장소의 기본 공개 범위는 비공개다.
- [새 과제 평가 방법](experiments/transfer/PROTOCOL.md)에는 고정 75% 깊이와 무작위 깊이, 같은 평균 깊이의 인접층 비교가 포함된다.

## 자동 선택 예시

실제 가중치를 넣었을 때 SmolLM2-135M-Instruct는 30층 중 12층, GPT-2는 12층 중 5층, Pythia-70M-deduped는 FP32에서 6층 중 5층을 남겼다. Pythia는 언어를 하나씩 제외한 8번 중 1번만 분기점이 잡혔다. 아래의 정확도 표는 기존 Qwen 실험에만 해당한다.

![Qwen2.5 1.5B에서는 16~20층 중 끝점 20층, 3B에서는 25~28층 중 시작점 25층을 선택했다.](docs/depth.svg)

주황색 선은 긍정과 부정의 은닉 상태 차행렬, 초록색 선은 두 답이 처음 달라지는 토큰의 로짓 차이에 대한 기울기에 대한 언어 간 코사인 유사도다. 음영은 방향 오류가 최소인 구간이고 파란 점선은 최종 선택이다.

## NumPy로 기존 결과 재현

Python 3.10 이상에서 저장소를 내려받고 최상위 폴더에서 실행한다. NumPy만으로 여섯 모델의 깊이를 선택하고 기존 측정 결과를 다시 계산할 수 있다.

```bash
python -m pip install .
llm2decision experiments/calibration --out policies
python examples/inspect_depth.py
python experiments/replay.py
```

```python
from llm2decision import select_npz

policy = select_npz("experiments/calibration/q15.npz")
print(policy["candidates"])       # [16, 17, 18, 19, 20]
print(policy["min_risk_depths"])  # [18, 19, 20]
print(policy["selected"])         # 20
```

## 선택 과정

1. 96개 보정 문항을 영어·중국어·일본어·한국어·스페인어·프랑스어·독일어·러시아어로 정렬한다. 각 언어에 맞는 답변 예시를 사용해 28개 언어 쌍의 평균 유사도를 두 신호별로 계산한다.
2. 각 깊이에서 그 이전에 두 신호가 모두 증가하지 않은 횟수와 이후에 모두 증가한 횟수를 더한다. 두 신호가 엇갈리면 벌점을 주지 않는다. 합이 최소인 깊이를 모두 남긴다.
3. 문항군 1,000회 재표집과 언어 하나씩 제외한 8개 조건에서 후보별 추가 오류를 구한다. 두 평균 중 큰 값을 최소화한다. 동률이면 양 끝점으로 자주 재현되는 깊이를 고르고, 그래도 같으면 얕은 쪽을 고른다.

판독기를 계산하려면 보정 문항의 정답이 필요하다. 평가 문항의 정답과 정확도는 층 선택에 사용하지 않는다. 전환의 근거가 부족하면 `selected`가 `None`이 된다.

## 이전 Qwen 평가 결과

층을 선택한 뒤 영어 CoLA·QNLI·COPA에서 각각 64개 입력을 평가했다. 원본은 같은 백본과 프롬프트에서 긍정·부정 답안 후보의 첫 토큰 점수를 비교했다.

| Qwen2.5-Instruct | 유지 블록 | 원본 | 75% 유지 | 자동 선택 |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 15 / 24 | 57.29% | 56.77% | 57.81% |
| 1.5B | 20 / 28 | 63.54% | 60.94% | 64.06% |
| 3B | 25 / 36 | 67.19% | 66.15% | 69.27% |

모두 원본과의 차이에 대한 95% 구간에 0이 포함된다. 3B는 선택한 25층보다 26층의 정확도가 1.04%p 높았다. 0.5B는 COPA에서 전부 부정으로 답했다. 기존 두 평가에서는 1.5B와 3B 모두 75% 깊이의 정확도가 더 높았다. 안정적으로 재현되는 경계와 정답률이 가장 높은 층은 다를 수 있다.

## Qwen2.5 기준 실험을 단계별로 재현하기

Linux CPU, Python 3.12와 curl 환경을 기준으로 한다. 패키지 설치 후 아래 예제를 실행하면 0.5B 모델의 보정, 선택, 내보내기와 8개 언어 점수 비교까지 진행할 수 있다.

```bash
cd runtime
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python download.py q25
python calibrate.py q25 --out refit --jobs 4
python export.py q25 --policy-dir refit --out compact
python compact/decision.py q25 --lang ko "고래는 포유류인가요?"
python check_export.py compact
```

모델 키는 0.5B가 `q25`, 1.5B가 `q15`, 3B가 `q30`이다. 이 기준 실행기의 입력 길이는 시연을 포함해 192토큰 미만이다. 일반 변환 경로에서는 원본 모델의 문맥 길이를 따른다. 코드에 [MIT 라이선스](LICENSE)를 적용했다. 외부 모델 가중치와 벤치마크 원문은 포함하지 않는다.

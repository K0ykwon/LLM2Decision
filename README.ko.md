# LLM2Decision

[English](README.md) · [선택 원리](docs/method.md) · [실험 재현](experiments/README.md) · [CPU 실행기](runtime/README.md)

**예·아니요를 판단하는 데 Transformer 블록이 몇 개나 필요할까?** LLM2Decision은 여러 언어의 은닉 상태와 기울기를 비교해 모델마다 유지할 블록 수를 한 번 정한다. 선택된 블록 뒤에 선형 판독기를 붙여 이진 판단을 수행한다.

![Qwen2.5 1.5B에서는 16~20층 중 끝점 20층, 3B에서는 25~28층 중 시작점 25층을 선택했다.](docs/depth.svg)

주황색 선은 긍정과 부정의 은닉 상태 차행렬, 초록색 선은 첫 토큰 로짓 차이의 기울기에 대한 언어 간 코사인 유사도다. 음영은 방향 오류가 최소인 구간이고 파란 점선은 최종 선택이다.

## 설치와 재현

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

## 평가 결과

층을 선택한 뒤 영어 CoLA·QNLI·COPA에서 각각 64개 입력을 평가했다. 원본은 같은 백본과 프롬프트에서 긍정·부정 답안 후보의 첫 토큰 점수를 비교했다.

| Qwen2.5-Instruct | 유지 블록 | 원본 | 75% 유지 | 자동 선택 |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 15 / 24 | 57.29% | 56.77% | 57.81% |
| 1.5B | 20 / 28 | 63.54% | 60.94% | 64.06% |
| 3B | 25 / 36 | 67.19% | 66.15% | 69.27% |

모두 원본과의 차이에 대한 95% 구간에 0이 포함된다. 3B는 선택한 25층보다 26층의 정확도가 1.04%p 높았다. 0.5B는 COPA에서 전부 부정으로 답했다. 기존 두 평가에서는 1.5B와 3B 모두 75% 깊이의 정확도가 더 높았다. 안정적으로 재현되는 경계와 정답률이 가장 높은 층은 다를 수 있다.

## 실제 모델 추출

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

모델 키는 0.5B가 `q25`, 1.5B가 `q15`, 3B가 `q30`이다. 실행기는 시연을 포함해 192토큰 미만인 이진 질문을 처리한다. 코드에 [MIT 라이선스](LICENSE)를 적용했다. 외부 모델 가중치와 벤치마크 원문은 포함하지 않는다.

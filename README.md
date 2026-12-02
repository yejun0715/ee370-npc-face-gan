# NPC 얼굴 스튜디오

게임 기획자가 NPC 얼굴 후보를 만들어 보고, 마음에 들었던 후보로 다시 돌아갈 수 있는 로컬 프로그램이다. 체크포인트, 두 시드, 혼합 비율을 고르면 64×64 RGB 얼굴이 생성된다. 중간 얼굴은 PNG로, 변화 과정은 11프레임 GIF로 저장한다. 모델을 직접 학습하고 다섯 조건을 같은 시드에서 비교했다.

**GitHub 저장소** [yejun0715/ee370-npc-face-gan](https://github.com/yejun0715/ee370-npc-face-gan)

![실제 브라우저에서 실행한 NPC 얼굴 스튜디오](results/studio_screen.png)

## 실행

검증 환경은 Windows x64 빌드 26300, Intel Core i7-1165G7 CPU, Python 3.11.4, PyTorch 2.11.0+cpu, NumPy 1.26.4, Pillow 12.2.0, Matplotlib 3.10.8이다. 학습 가중치 다섯 개가 포함돼 있어 시연은 모델을 즉시 불러온다. 아래 명령은 `README.md`가 있는 폴더의 PowerShell에서 실행한다.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/studio.py --open
```

브라우저 주소는 `http://127.0.0.1:8765`다. 포트를 이미 사용 중이면 마지막 명령에 `--port 8766`을 붙인다. 종료는 터미널에서 Ctrl+C를 누른다. macOS·Linux에서는 Python 3.11 환경을 준비하고 위 명령의 파이썬 경로를 `.venv/bin/python`으로 바꾼다. 실행 검증은 위 Windows 환경에서 했다.

1. **기본 · 1 에폭**과 **기본 · 30 에폭**을 번갈아 선택해 시드 42, 87의 변화를 본다.
2. **낮은 D 학습률 · 80 에폭**에서 시드 A에 1001, B에 1018을 입력하고 **시드 적용**을 누른다. 0~2,147,483,647 사이 정수를 쓸 수 있다.
3. 슬라이더나 아래의 축소 그림으로 0~100%를 이동한다. **선택한 얼굴 PNG**와 **11단계 보간 GIF**를 저장한다. PNG 파일명에 실험·에폭·두 시드·혼합 단계가 남는다.

## 수업에서 확장한 부분

| 수업 | 프로그램에서 작동하는 곳 |
|---|---|
| 10강 GAN | 흑백 숫자의 생성기·판별기 교대 학습을 컬러 정면 얼굴로 확장했다. D를 학습할 때 생성 결과의 그래프를 끊고, G를 학습할 때 D 파라미터를 고정한다. |
| 8강 CNN | 생성기는 100차원 벡터를 4×4 특징맵으로 옮긴 뒤 8·16·32·64픽셀로 확대한다. 판별기는 64×64 RGB 이미지를 합성곱으로 줄여 점수 하나를 낸다. |
| 5강 랜덤 | CPU 난수 생성기를 시드별로 초기화해 같은 잠재벡터를 재생성한다. 두 벡터를 `(1-t)·zA + t·zB`로 섞어 새로운 얼굴을 추론한다. |
| Git | 기존 Colab 전처리에서 시작해 모델 학습, 탐색 화면, 대조 실험, 평가 결과를 기능별로 기록했다. |

구현은 `src/model.py`의 네트워크·추론, `src/train.py`의 교대 학습, `src/studio.py`와 같은 폴더의 HTML·CSS·JS로 나눴다. 첫 배치에서 실제로 두 모델의 가중치가 변하는지 검사한다. 생성기는 696,144개, 판별기는 391,968개의 파라미터를 갖는다. 배포용 체크포인트에는 추론에 필요한 생성기 상태를 담았다.

## 입력과 학습 재현

제출 ZIP의 `data/day01_data.zip`에는 2,000장의 PNG, 원본 파일 명단, 출처와 미리보기가 들어 있다. 그대로 둔 채 사용한다. SHA-256은 `2649f45567b1aa2c36539b7dfcbda940c0af7bcdbb3dc3c2b8caf5984c0f0bd8`이다. GitHub에서만 받은 경우에는 **재학습·전체 평가** 전에 [전처리 노트북](src/01_prepare_data.ipynb)을 Colab에서 위부터 실행하고 만들어진 `day01_data.zip`을 프로젝트의 `data/` 폴더에 넣는다. 새로 만든 ZIP은 내부 시간 정보에 따라 파일 자체의 해시가 달라질 수 있다.

Google Cartoon Set 10k에서 시드 42로 2,000장을 선정했다. 투명 배경을 흰색으로 합성한 뒤 64×64로 축소했다. 학습은 시드 370, 배치 64, 마지막 배치 16, 에폭당 32회 갱신이다. Adam의 β는 0.5와 0.999, 생성기 학습률은 0.0002다. 기본 실험의 판별기 학습률은 0.0002, 비교 실험은 0.0001이다. 같은 초기화와 데이터 순서를 사용했고 각각 30에폭과 80에폭을 실행했다. 30에폭끼리 비교하면 학습률 변화, 낮은 학습률의 30·80에폭을 비교하면 추가 학습의 영향을 볼 수 있다.

아래 첫 두 명령은 **동봉된 가중치**의 수치와 시각 판독 집계를 다시 검산한다. 결과는 `runs/check`에 기록된다.

```powershell
.\.venv\Scripts\python.exe src/evaluate.py --output runs/check
.\.venv\Scripts\python.exe src/review_scores.py
```

처음부터 재학습하려면 새 출력 폴더에서 다음 세 줄을 실행한다. 기본과 비교 실험은 같은 PC·같은 소프트웨어 설정을 사용한다. 다른 하드웨어나 라이브러리에서는 부동소수점 연산과 학습 결과가 달라질 수 있다.

```powershell
.\.venv\Scripts\python.exe src/train.py --output runs/replay --epochs 30
.\.venv\Scripts\python.exe src/train.py --output runs/replay/lower_d --epochs 80 --d-rate 0.0001
.\.venv\Scripts\python.exe src/evaluate.py --source runs/replay --output runs/replay_eval
```

## 무엇이 달라졌나

평가 시드는 **1000~1049**다. 형태는 조건과 시드를 가린 250장의 섞인 그림을 Codex가 한 차례 판독했다. 얼굴 윤곽·서로 구분되는 양쪽 눈(또는 렌즈)·코 아래에서 구분되는 입을 모두 볼 수 있으면 P, 윤곽이 불분명하면 N, 양쪽 눈이 불분명하면 E, 입이 불분명하면 M으로 기록했다. 뒤의 항목은 앞의 조건을 만족한 경우에 판단했다. 판독 그림과 ID 대응표, 개별 판정, 집계값을 함께 제공한다. 사람이 독립적으로 재판독한 결과는 아직 없다. [판독 그림](results/blind) · [개별 판정](results/visual_review.csv) · [집계](results/visual_scores.csv)

| 조건 | 형태 판독 통과 | 평균 픽셀 차이 | 모서리 흰색 오차 |
|---|---:|---:|---:|
| 기본 1에폭 | 0/50 | 4.04 | 123.58 |
| 기본 10에폭 | 0/50 | 1.62 | 124.37 |
| 기본 30에폭 | 14/50 (28%) | 12.34 | 52.06 |
| 낮은 D 학습률 30에폭 | 50/50 (100%) | 16.56 | 23.80 |
| 낮은 D 학습률 80에폭 | 48/50 (96%) | 16.65 | 4.26 |
| 학습 입력 50장 | — | 23.49 | 0.00 |

평균 픽셀 차이는 50장의 서로 다른 모든 쌍(1,225쌍)에서 대응하는 RGB 값의 절대차를 평균한 값이다. 모서리 오차는 네 모서리의 8×8 영역에서 흰색(255)과의 절대차다. 둘 다 RGB 한 채널의 0~255 단위를 쓴다. 학습 입력 50장은 고정 난수로 뽑은 분포 참고 표본이다. 다양성에는 색 잡음도 영향을 주고, 모서리 오차는 흰 배경만 평가한다. [원자료](results/pixel_metrics.csv)

- **기본 30에폭은 계획서 목표 40/50에 미달했다.** 기본 10에폭에서 D 손실 0.003, G 손실 7.15였고 출력은 잡음에 가까웠다. D가 초기에 진짜와 가짜를 쉽게 구분했다는 해석에 따라 D의 학습률만 절반으로 낮췄다. 같은 30에폭에서 형태 통과가 14장에서 50장으로 늘었다. 학습 초기화 한 번과 한 판독자의 결과다. [같은 시드의 갤러리](results/epoch_gallery.png) · [손실 곡선](results/loss_curves.png)
- **학습을 더 했을 때 모든 지표가 함께 좋아지지는 않았다.** 낮은 D 학습률에서 30→80에폭의 모서리 오차는 23.80에서 4.26으로 낮아졌고, 형태 통과는 50장에서 48장으로 줄었다. 80에폭의 시드 1039는 눈, 1027은 입을 구분하기 어려웠다. 화면에서 해당 시드로 돌아가 실패를 재현할 수 있다. [판독 근거](results/visual_review.csv)
- **다양성에는 한계가 남았다.** 80에폭의 가장 가까운 쌍인 시드 1036과 1038의 평균 차이는 2.08이었다. 입력 표본에서 가장 가까운 쌍의 5.11보다 작다. 몇몇 시드가 닮은 출력으로 몰리는 사례다. 2,000장의 정면 화풍에 한정했고 학습 시드도 한 번이어서 다른 데이터·초기화에서의 재현 여부가 다음 실험이다. [비슷한 얼굴 쌍](results/nearest_examples.png) · [모든 조건의 최솟값](results/nearest_pairs.csv)
- **기능 검사는 100/100을 통과했다.** 다섯 체크포인트에서 시드 10개씩 재로딩 후 픽셀 일치 50회, 시드 쌍 5개씩 양 끝 2장과 단독 결과의 픽셀 일치 50회를 확인했다. 브라우저가 내려받은 PNG도 화면과 일치했고 GIF는 11프레임이었다. [픽셀 해시](results/functional_checks.csv) · [보간 결과](results/interpolation.gif)

## AI 활용과 검증

| 도구와 용도 | 확인한 내용 |
|---|---|
| ChatGPT로 초기에 주제와 데이터 준비 실습을 구상하고 전처리 Colab 노트북을 작성 | 원본 해시 확인, 변환한 2,000장의 명단·크기·RGB 모드를 검사했다. 실행 출력이 남은 노트북을 포함했다. |
| OpenAI Codex로 PyTorch 구현·웹 화면·실험 스크립트 작성, 학습과 비교 실험 수행 | 실제 CPU에서 두 학습을 끝까지 실행했다. 첫 배치의 G/D 가중치 변경, 세부 손실 CSV, 모델 재로딩 및 보간 검사를 확인했다. |
| Codex로 블라인드 그림의 형태 판독, 결과 해석과 발표 자료·자막 초안 작성 | 판독 ID와 원자료 CSV를 대조했다. 슬라이드와 수치는 저장한 결과로 만들고 데모는 로컬 프로그램을 실제 조작해 녹화했다. |

## 출처

- 경희대학교 전자공학과 최기호, 소프트웨어랩 5강 *Random processing*, 8강 *CNN*, 10강 *Generative Adversarial Network*. 10강의 교대 학습 개념을 컬러 데이터로 확장했다.
- Google LLC, Cartoon Set v1.0. 그림 Shiraz Fuman. 원본에서 일부를 선정하고 배경 합성·크기 변환을 적용했다. 원본 및 변환 데이터의 라이선스는 CC BY 4.0이다. [데이터 설명](https://google.github.io/cartoonset/download.html) · [라이선스](https://creativecommons.org/licenses/by/4.0/)
- A. Radford, L. Metz, S. Chintala. *Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks*. 합성곱 기반 생성기·판별기의 설계 근거로 참고했다. [원 논문](https://arxiv.org/abs/1511.06434)
- Nathan Inkawhich, PyTorch *DCGAN Tutorial*. 전치 합성곱, 초기화와 교대 학습 순서를 참고해 64×64 소형 모델을 구현했다. [공식 튜토리얼 소스](https://github.com/pytorch/tutorials/blob/main/beginner_source/dcgan_faces_tutorial.py)

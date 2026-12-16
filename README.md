# LinkSwipe ML · 유튜브 영상 분류 성능 검증

학교 팀 프로젝트 [LinkSwipe AI 서버](https://github.com/deepfive-capstone/ai-server)에서 담당한 콘텐츠 분류 모델 학습을 바탕으로 평가 방식을 검토한 개인 후속 실험이다. 이 저장소는 팀 서버와 독립적으로 실행된다.

## 실험 질문

제목과 자막으로 영상을 분류할 때 채널명을 추가하면 정확도가 높아질까? 학습에서 본 적 없는 채널에도 같은 성능을 기대할 수 있을까?

| 실험 | 평가 방법 | 기존 로컬 실행 결과 |
|---|---|---|
| EXP 01 | 제목·채널명·자막으로 TF-IDF + LinearSVC 학습 | 71/78 (91.03%) |
| EXP 02 | EXP 01 예측을 데이터 출처별로 집계 | human 40/47 (85.11%), synthetic_clean 31/31 (100%) |
| EXP 03 | 같은 분할에서 채널명 입력 제거 | 71/78 (91.03%) |
| EXP 04 | human 표본으로 영상 단위와 채널 단위 5겹 교차검증 비교 | 실행 후 metrics.csv 확인 |

앞 세 실험은 전체 388건을 카테고리별 비율에 맞춰 8대 2로 나눴다. 단일 분할에서 정확도가 같아도 영상별 예측은 달라질 수 있어 변경 건수를 별도로 계산한다. 출처별 정확도 차이만으로 합성 데이터의 학습 효과를 판단할 수 없다.

## EXP 04 정제 기준

- URL에서 손상된 영상 ID를 복구하고 제목과 채널명의 앞뒤 공백을 제거한다.
- 동일 영상 ID의 제목, 채널명, 카테고리가 일치할 때만 가장 작은 행 ID를 남긴다. 자막이 다른 경우에도 같은 규칙을 적용한다. 이 규칙은 자막 품질을 보장하지 않는다.
- 채널명이 없는 행은 두 평가에서 모두 제외한다. 채널 표시명으로 그룹을 구성하므로 동명이거나 이름이 바뀐 채널을 완벽히 구분할 수 없다.
- 두 방식 모두 같은 표본의 제목과 자막을 사용한다. 각 폴드의 학습 데이터로만 TF-IDF와 분류기를 학습한다. 채널 단위 평가에서는 학습·평가 채널이 겹치면 실행을 중단한다.
- OOF 지표는 각 영상을 평가용으로 한 번씩 예측한 결과를 모아 계산한다. 폴드마다 카테고리 구성이 달라질 수 있으므로 분할 간 성능 차이를 인과 효과로 단정하지 않는다.

## 실행

사용 권한이 있는 원본 CSV를 `data/raw/dataset_cleaned.csv`에 둔다. 필수 열은 id, video_id, url, title, channel, transcript, category, source_type이다. 데이터와 모델은 배포하지 않는다.

```bash
python -m pip install -r requirements.txt
python experiments/run.py
```

실행마다 `data/processed/` 아래에 별도 폴더를 만든다. baseline.csv와 metrics.csv는 집계 지표, predictions.csv와 baseline_predictions.csv는 개별 예측이다. human_eval.csv와 excluded.csv는 정제 결과와 제외 내역이다. versions.txt에 환경과 입력 파일 해시를 기록한다. 원본과 개별 결과는 로컬에 보관한다.

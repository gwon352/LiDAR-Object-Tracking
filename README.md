# LiDAR Object Tracking

연속된 3차원 점군에서 물체의 위치와 크기를 추출하고, 관측 순서가 바뀌거나 검출이 일시적으로 끊겨도 ID를 유지하는 Python 추적기입니다. 합성 예제는 ROS와 녹화 파일 없이 실행할 수 있습니다.

## 바로 실행

Python 3.12 환경에서 저장소 루트를 작업 폴더로 사용합니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
python -m unittest -v
```

[데모](demo.py)는 평면 위에서 서로 다른 방향으로 움직이는 두 점군을 12프레임 만듭니다. 처음 두 프레임은 확정 전이므로 목록이 비어 있고, 세 번째부터 두 물체의 ID가 표시됩니다.

## 처리 흐름

```mermaid
flowchart LR
    A[XYZ 점군] --> B[관심 영역과 5cm 복셀]
    B --> C[RANSAC 지면 제거]
    C --> D[HDBSCAN 군집화]
    D --> E[중심과 크기 추정]
    E --> F[예측과 관측 연결]
    F --> G[ID와 속도 추정]
```

| 구성 | 주요 동작 |
| --- | --- |
| [점군 전처리](pointcloud.py) | 유효한 점을 선택하고 지면을 제거합니다. 중심 거리가 0.5 m 이내인 조각을 병합합니다. |
| [다중 물체 추적](tracking.py) | 등속도 칼만 필터로 평면 위치와 속도를 예측합니다. 거리와 크기 차이를 비용으로 사용해 관측과 예측을 연결합니다. |
| [ROS 1 연결부](scripts/lidar_clustering.py) | 필요한 경우 오도메트리 좌표계에서 추적하고 LiDAR 기준으로 결과를 전달합니다. 좌표계 전환 시 추적 목록을 비웁니다. |

기본 설정에서 중심 거리가 1.5 m를 넘는 연결은 제외합니다. 3회 연속 검출한 물체를 확정하고, 관측이 5프레임을 초과해 누락되면 제거합니다.

## ROS 1 선택 실행

catkin과 ROS 1 Python 메시지가 준비된 환경에서 소스 폴더를 `src/lidar_pkg`로 배치합니다. ROS가 사용하는 Python에 수치 연산 및 군집화 의존성을 설치해야 합니다. 제공된 의존성 조합은 Python 3.12의 독립 실행용입니다.

```bash
catkin_make
source devel/setup.bash
roslaunch lidar_pkg lidar_clustering.launch
```

[실행 설정](launch/lidar_clustering.launch)의 기본 입력은 `/velodyne_points`와 `/odom`입니다. 출력은 `/cluster_positions`의 [추적 메시지](msg/Cluster.msg), `/lidar_clusters`의 RViz 상자와 `/downsampled_points`의 전처리 점군입니다.

## 검증 범위

기존 추적 로직과 메시지를 분리하고 공개용 점군 전처리와 ROS 연결부를 재구성했습니다. 수업 배포본과 팀 주행 코드, 센서 녹화본은 포함하지 않습니다.

[테스트 5개](test_tracking.py)로 합성 점군 추적, 순서 변경 및 관측 누락, 비정상 입력, 인접 군집 병합, 좌표 변환 왕복을 확인했습니다. 실제 차량·센서 입력에 대한 성능과 ROS 1 연결은 미검증입니다. 평면을 지면으로 가정하므로 경사나 큰 벽이 있는 장면은 별도 검증이 필요합니다.

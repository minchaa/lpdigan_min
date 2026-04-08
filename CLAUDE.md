# LPDi GAN

License Plate De-Identification GAN - 번호판 비식별화를 위한 GAN 기반 방법.
원본 이미지의 번호판을 합성 번호판으로 교체하여 프라이버시를 보호하면서 데이터 유틸리티를 보존한다.

## 핵심 원칙: 논문 재현

이 프로젝트의 목표는 논문 "LPDi GAN: A License Plate De-Identification Method to Preserve Strong Data Utility"의 내용을 **원문 그대로** 재현하는 것이다.
- 아키텍처, 데이터 전처리, 하이퍼파라미터 등 모든 구현은 논문을 기준으로 한다.
- 더 나은 방법이 있더라도 논문에 기술된 방식을 우선 따른다.
- 임의 개선이나 변경을 하지 않는다.

## Quick Start

```bash
pip install -r requirements.txt

# Training
python train.py --config configs/default.yaml --data_root /path/to/ccpd_base

# Evaluation (LPIPS)
python evaluate.py --checkpoint checkpoints/best.pth --data_root /path/to/ccpd_base

# Inference
python test.py --checkpoint checkpoints/best.pth --input_dir /path/to/images --output_dir ./results
```

## Architecture

Generator는 3개 입력을 받아 합성 LP 이미지를 생성:
- **x1**: LP 템플릿 (표준 문자 이미지 조합, 3x256x256)
- **x2**: 비LP 배경 (LP 영역 블랙마스킹, 3x256x256)
- **x3**: LP 스타일 (원본 LP에서 추출한 픽셀 행, 3x256x256)

주요 모듈:
- **EBP Module**: U-shaped 구조, 배경 조명/기하학 특징 추출
- **LPSE Module**: Sequential 구조, LP 스타일 특징 추출
- **Encoder**: 4단계 다운샘플링 + EBP/LPSE 특징 퓨전
- **Decoder**: ResBlock + skip connection 업샘플링
- **Discriminator**: PatchGAN (32x32 패치 출력)

Loss: BCE adversarial + 100 * L1 reconstruction

## Project Structure

```
models/          # 네트워크 모듈 (blocks, encoder, decoder, EBP, LPSE, generator, discriminator)
data/            # 데이터 파이프라인 (CCPD2019 dataset, LP template assembly)
losses/          # 손실 함수
utils/           # 체크포인트, 시각화 유틸리티
configs/         # YAML 설정 파일
assets/lp_chars/ # 표준 LP 문자 이미지
```

## Dataset

CCPD2019 (Chinese City Parking Dataset) 사용. 파일명에 모든 어노테이션 인코딩됨.
필터링: province='wan', tilt angles 0-24도.

## Conventions

- PyTorch 기반 구현
- 이미지 범위: [-1, 1] (Tanh 출력)
- Batch 차원 포함: (B, C, H, W)
- Adam optimizer: lr=0.0002, beta1=0.5, beta2=0.999

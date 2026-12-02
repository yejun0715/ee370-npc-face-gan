"""64×64 컬러 아바타용 DCGAN과 재현 가능한 추론 함수."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
LATENT = 100
WIDTH = 24
EPOCHS = (1, 10, 30)
MAX_SEED = 2**31 - 1


class Generator(nn.Sequential):
    def __init__(self, width=WIDTH):
        layers = []
        channels = [LATENT, width * 8, width * 4, width * 2, width]
        for index, (inputs, outputs) in enumerate(zip(channels, channels[1:])):
            stride, padding = (1, 0) if index == 0 else (2, 1)
            layers.extend([
                nn.ConvTranspose2d(inputs, outputs, 4, stride, padding, bias=False),
                nn.BatchNorm2d(outputs),
                nn.ReLU(inplace=True),
            ])
        layers.extend([nn.ConvTranspose2d(width, 3, 4, 2, 1, bias=False), nn.Tanh()])
        super().__init__(*layers)


class Discriminator(nn.Sequential):
    def __init__(self, width=WIDTH):
        layers = []
        channels = [3, width, width * 2, width * 4, width * 8]
        for index, (inputs, outputs) in enumerate(zip(channels, channels[1:])):
            layers.append(nn.Conv2d(inputs, outputs, 4, 2, 1, bias=False))
            if index:
                layers.append(nn.BatchNorm2d(outputs))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        # BCEWithLogitsLoss가 시그모이드까지 계산하므로 점수를 그대로 반환한다.
        layers.extend([nn.Conv2d(width * 8, 1, 4, bias=False), nn.Flatten()])
        super().__init__(*layers)


def initialize(layer):
    if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(layer.weight, 0, 0.02)
    elif isinstance(layer, nn.BatchNorm2d):
        nn.init.normal_(layer.weight, 1, 0.02)
        nn.init.zeros_(layer.bias)


def load_generator(epoch=30, directory=None):
    directory = ROOT / "results" / "models" if directory is None else Path(directory)
    state = torch.load(directory / f"generator_e{epoch:02}.pt",
                       map_location="cpu", weights_only=True)
    if state["epoch"] != epoch or state["latent"] != LATENT:
        raise ValueError("체크포인트의 에폭 또는 잠재 차원을 확인하세요.")
    model = Generator(state["width"])
    model.load_state_dict(state["generator"])
    return model.eval()


def latent(seed):
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"시드는 0~{MAX_SEED} 사이의 정수여야 합니다.")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(1, LATENT, 1, 1, generator=rng)


@torch.inference_mode()
def face(model, vector):
    # 항상 1장씩 같은 경로로 추론해 단독 생성과 보간 끝점의 픽셀을 일치시킨다.
    output = model(vector)[0].permute(1, 2, 0)
    pixels = output.add(1).mul(127.5).round().clamp(0, 255).byte().numpy()
    return Image.fromarray(np.ascontiguousarray(pixels))


def between(model, seed_a, seed_b, step):
    if not 0 <= step <= 10:
        raise ValueError("보간 단계는 0~10입니다.")
    a, b = latent(seed_a), latent(seed_b)
    vector = a if step == 0 else b if step == 10 else torch.lerp(a, b, step / 10)
    return face(model, vector)

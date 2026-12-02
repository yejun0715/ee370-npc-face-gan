"""저장된 Cartoon Set 2,000장으로 DCGAN을 학습한다. 예: python src/train.py"""
import argparse
import csv
import hashlib
import io
import json
import os
import platform
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from model import ROOT, EPOCHS, LATENT, WIDTH, Discriminator, Generator, initialize

TRAIN_SEED = 370
BATCH = 64
RATE = 0.0002


def read_faces(archive):
    with zipfile.ZipFile(archive) as bundle:
        names = sorted(n for n in bundle.namelist() if n.startswith("data/train64/") and n.endswith(".png"))
        manifest = {Path(n).name for n in bundle.read("data/train_files.txt").decode().splitlines()}
        if len(names) != 2000 or manifest != {Path(n).name for n in names}:
            raise ValueError("학습 이미지 2,000장과 명단이 일치해야 합니다.")
        pixels = []
        for name in names:
            with Image.open(io.BytesIO(bundle.read(name))) as image:
                if image.mode != "RGB" or image.size != (64, 64):
                    raise ValueError(f"잘못된 입력 이미지: {name}")
                pixels.append(np.array(image))
    return np.stack(pixels)


def train(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("결과가 있는 폴더입니다. 새 --output 경로를 사용하세요.")
    args.output.mkdir(parents=True, exist_ok=True)
    models = args.output / "models"
    models.mkdir(exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(TRAIN_SEED)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA를 사용할 수 없습니다. --device cpu를 선택하세요.")
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = False
    pixels = read_faces(args.data)
    images = torch.from_numpy(pixels).permute(0, 3, 1, 2).float().div_(127.5).sub_(1)
    generator = Generator().to(device, memory_format=torch.channels_last)
    discriminator = Discriminator().to(device, memory_format=torch.channels_last)
    generator.apply(initialize)
    discriminator.apply(initialize)
    opt_g = torch.optim.Adam(generator.parameters(), lr=RATE, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=args.d_rate, betas=(0.5, 0.999))
    loss_function = nn.BCEWithLogitsLoss()
    metadata = dict(train_seed=TRAIN_SEED, samples=len(images), latent=LATENT, width=WIDTH,
                    batch_size=BATCH, learning_rate=RATE, discriminator_rate=args.d_rate, epochs=args.epochs, device=str(device),
                    torch_version=str(torch.__version__), threads=args.threads, python=platform.python_version(),
                    data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                    generator_parameters=sum(p.numel() for p in generator.parameters()),
                    discriminator_parameters=sum(p.numel() for p in discriminator.parameters()))
    (args.output / "training_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with (args.output / "training_loss.csv").open("w", newline="", encoding="utf-8") as log:
        writer = csv.writer(log)
        writer.writerow(["epoch", "samples", "batches", "d_loss", "g_loss", "seconds"])
        for epoch in range(1, args.epochs + 1):
            start = time.monotonic()
            total_d = total_g = 0.0
            batches = torch.randperm(len(images)).split(BATCH)
            for batch_index, indices in enumerate(batches):
                real = images[indices].to(device, memory_format=torch.channels_last)
                noise = torch.randn(len(indices), LATENT, 1, 1, device=device)
                fake = generator(noise)
                # D 학습 때 fake의 그래프를 끊어 G의 가중치로 미분이 흐르지 않게 한다.
                opt_d.zero_grad(set_to_none=True)
                real_scores, fake_scores = discriminator(real), discriminator(fake.detach())
                d_loss = (loss_function(real_scores, torch.ones_like(real_scores)) +
                          loss_function(fake_scores, torch.zeros_like(fake_scores)))
                first = epoch == 1 and batch_index == 0
                if first:
                    old_d = discriminator[0].weight.detach().clone()
                    old_g = generator[0].weight.detach().clone()
                d_loss.backward()
                opt_d.step()
                # D는 점수를 제공하고 G만 갱신한다.
                discriminator.requires_grad_(False)
                opt_g.zero_grad(set_to_none=True)
                scores = discriminator(fake)
                g_loss = loss_function(scores, torch.ones_like(scores))
                g_loss.backward()
                opt_g.step()
                discriminator.requires_grad_(True)
                if first:
                    if torch.equal(old_d, discriminator[0].weight) or torch.equal(old_g, generator[0].weight):
                        raise RuntimeError("첫 배치에서 D 또는 G 가중치가 갱신되지 않았습니다.")
                    print("첫 배치 G/D 가중치 갱신 확인", flush=True)
                total_d += d_loss.item() * len(indices)
                total_g += g_loss.item() * len(indices)
            d_mean, g_mean = total_d / len(images), total_g / len(images)
            if not np.isfinite([d_mean, g_mean]).all():
                raise RuntimeError(f"에폭 {epoch}: 손실값이 유한하지 않습니다.")
            duration = time.monotonic() - start
            writer.writerow([epoch, len(images), len(batches), f"{d_mean:.7f}", f"{g_mean:.7f}", f"{duration:.2f}"])
            log.flush()
            if epoch in EPOCHS or epoch == args.epochs:
                path = models / f"generator_e{epoch:02}.pt"
                temp = path.with_suffix(".tmp")
                torch.save(dict(epoch=epoch, width=WIDTH, latent=LATENT, generator=generator.state_dict()), temp)
                os.replace(temp, path)
            print(f"epoch {epoch:02}  D={d_mean:.3f}  G={g_mean:.3f}  {duration:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "day01_data.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "retrain")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--d-rate", type=float, default=RATE, help="판별기의 학습률")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    options = parser.parse_args()
    if options.epochs < 1 or options.threads < 1:
        parser.error("에폭과 스레드 수는 1 이상이어야 합니다.")
    if not 0 < options.d_rate < 1:
        parser.error("판별기 학습률은 0과 1 사이여야 합니다.")
    train(options)

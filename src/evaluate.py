"""실제 체크포인트로 고정 시드 평가, 원자료 CSV 및 판독용 그림을 작성한다."""
import argparse
import csv
import hashlib
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from model import ROOT, between, face, latent, load_generator
from train import read_faces

SEEDS = range(1000, 1050)
PAIRS = [(42, 87), (0, 1), (123, 456), (1005, 1019), (1038, 1049)]
STAGES = [("base01", 1, "base"), ("base10", 10, "base"), ("base30", 30, "base"),
          ("slow30", 30, "lower_d"), ("slow80", 80, "lower_d")]
COLORS = ["#49796a", "#b95c39"]


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, headers, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(headers)
        writer.writerows(rows)


def compare_pixels(images):
    # 서로 다른 50장의 모든 1,225쌍을 비교한다. RGB 채널 값의 범위는 0~255다.
    pixels = np.asarray(images, dtype=np.float32)
    total = 0.0
    lowest = (float("inf"), 0, 1)
    n = len(pixels)
    for i, image in enumerate(pixels[:-1]):
        pair_mae = np.abs(pixels[i + 1:] - image).mean(axis=(1, 2, 3))
        total += float(pair_mae.sum())
        offset = int(np.argmin(pair_mae))
        lowest = min(lowest, (float(pair_mae[offset]), i, i + 1 + offset))
    distance = total / (n * (n - 1) / 2)
    corners = np.stack([pixels[:, :8, :8], pixels[:, -8:, :8],
                        pixels[:, :8, -8:], pixels[:, -8:, -8:]])
    return round(distance, 4), round(float((255 - corners).mean()), 4), lowest


def grid(items, columns, cell=104):
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 13)
    except OSError:
        font = ImageFont.load_default(size=13)
    rows = (len(items) + columns - 1) // columns
    out = Image.new("RGB", (columns * cell, rows * (cell + 21)), "#f2f3ed")
    draw = ImageDraw.Draw(out)
    for i, (label, im) in enumerate(items):
        x = (i % columns) * cell
        y = (i // columns) * (cell + 21)
        size = cell - 6
        out.paste(im.resize((size, size), Image.Resampling.NEAREST), (x + 3, y + 2))
        draw.text((x + 4, y + cell + 1), label, fill="#213c31", font=font)
    return out


def blind_sheets(output, samples):
    order = [(stage, seed) for stage, _, _ in STAGES for seed in SEEDS]
    random.Random(710).shuffle(order)
    blind = output / "blind"
    blind.mkdir(exist_ok=True)
    write_csv(blind / "key.csv", ["id", "stage", "seed"],
              [(i, stage, seed) for i, (stage, seed) in enumerate(order, start=1)])
    for start in range(0, len(order), 25):
        items = [(f"ID {i + 1:03}", samples[order[i]]) for i in range(start, min(start + 25, len(order)))]
        grid(items, 5, 112).save(blind / f"sheet_{start // 25 + 1:02}.png")


def plot_losses(source, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7), constrained_layout=True)
    for ax, directory, title in zip(axes, [source, source / "lower_d"],
                                    ["Baseline: D lr = 0.0002", "Reduced D lr = 0.0001"]):
        rows = csv_rows(directory / "training_loss.csv")
        for name, field, color in zip(["Generator", "Discriminator"], ["g_loss", "d_loss"], COLORS):
            ax.plot([int(r["epoch"]) for r in rows], [float(r[field]) for r in rows], label=name,
                    color=color, linewidth=2)
        ax.set(title=title, xlabel="Epoch", ylabel="BCE loss (per image)", ylim=(0, 9))
        ax.spines[["right", "top"]].set_visible(False)
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=.18)
    fig.savefig(output / "loss_curves.png", dpi=160)
    plt.close(fig)


def evaluate(source, data, output):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    real = read_faces(data)
    selected = np.random.default_rng(370).choice(len(real), 50, replace=False)
    distance, corner, (minimum, first, second) = compare_pixels(real[selected])
    metrics = [("training_reference", distance, corner)]
    nearest = [("training_reference", int(selected[first]), int(selected[second]), round(minimum, 4))]
    close_examples = []
    samples, validation = {}, []
    for stage, epoch, run in STAGES:
        directory = (source if run == "base" else source / run) / "models"
        model = load_generator(epoch, directory)
        faces = []
        for seed in SEEDS:
            im = face(model, latent(seed))
            samples[(stage, seed)] = im
            faces.append(np.asarray(im))
        distance, corner, (minimum, first, second) = compare_pixels(faces)
        metrics.append((stage, distance, corner))
        nearest.append((stage, SEEDS[first], SEEDS[second], round(minimum, 4)))
        if stage in ("base30", "slow30", "slow80"):
            for index in (first, second):
                seed = SEEDS[index]
                close_examples.append((f"{stage} / {seed}", samples[(stage, seed)]))
        # 디스크에서 다시 불러온 모델로 같은 10개 시드를 재생성한다.
        fresh = load_generator(epoch, directory)
        for seed in list(SEEDS)[:10]:
            initial = samples[(stage, seed)].tobytes()
            repeated = face(fresh, latent(seed)).tobytes()
            validation.append((stage, "reload", seed, "", "", initial == repeated,
                               hashlib.sha256(repeated).hexdigest()))
        for a, b in PAIRS:
            for step, seed in [(0, a), (10, b)]:
                single = face(fresh, latent(seed)).tobytes()
                mixed = between(model, a, b, step).tobytes()
                validation.append((stage, "endpoint", a, b, step, single == mixed,
                                   hashlib.sha256(mixed).hexdigest()))
        if stage == "slow80":
            frames = [between(model, 42, 87, i) for i in range(11)]
            grid([(f"{i*10}%", im) for i, im in enumerate(frames)], 11, 90).save(output / "interpolation.png")
            frames[0].save(output / "interpolation.gif", save_all=True, append_images=frames[1:],
                           duration=180, loop=0, optimize=False)
    write_csv(output / "pixel_metrics.csv", ["stage", "mean_pair_mae_rgb", "corner_mae_to_white_rgb"], metrics)
    write_csv(output / "functional_checks.csv", ["stage", "test", "seed_a", "seed_b", "step", "equal", "pixel_sha256"], validation)
    if not all(row[-2] for row in validation):
        raise RuntimeError("시드 재현 또는 보간 끝점 검사가 실패했습니다.")
    gallery = [(f"{stage} / {seed}", samples[(stage, seed)]) for stage, _, _ in STAGES for seed in list(SEEDS)[:8]]
    grid(gallery, 8, 106).save(output / "epoch_gallery.png")
    write_csv(output / "nearest_pairs.csv", ["stage", "seed_or_data_index_a", "seed_or_data_index_b", "mae_rgb"], nearest)
    grid(close_examples, 2, 128).save(output / "nearest_examples.png")
    blind_sheets(output, samples)
    plot_losses(source, output)
    print(f"Images {len(samples)}; {len(validation)} / {len(validation)} pixel equality checks passed.")
    for row in metrics:
        print(*row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "results")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "day01_data.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "evaluation")
    args = parser.parse_args()
    evaluate(args.source, args.data, args.output)

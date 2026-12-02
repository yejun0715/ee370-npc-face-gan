"""시각 판독 원자료와 블라인드 대응표를 검산한다."""
import argparse
import csv
from collections import Counter
from pathlib import Path

from model import ROOT


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify(directory):
    ratings = rows(directory / "visual_review.csv")
    mapping = rows(directory / "blind" / "key.csv")
    if [(r["id"], r["stage"], r["seed"]) for r in ratings] != [
        (r["id"], r["stage"], r["seed"]) for r in mapping
    ]:
        raise ValueError("판독 원자료와 대응표의 ID·조건·시드가 일치하지 않습니다.")
    for saved in rows(directory / "visual_scores.csv"):
        stage = saved["stage"]
        observations = [r for r in ratings if r["stage"] == stage]
        counts = Counter(r["code"] for r in observations)
        if set(counts) - set("NEMP") or len({r["seed"] for r in observations}) != 50:
            raise ValueError(f"{stage} 판정 기호 또는 시드 목록이 잘못되었습니다.")
        observed = (len(observations), counts["P"], counts["P"] * 2, counts["N"], counts["E"], counts["M"])
        columns = ("sample_count", "pass_count", "pass_percent", "no_outline", "eyes_unclear", "mouth_unclear")
        if tuple(int(saved[name]) for name in columns) != observed:
            raise ValueError(f"{stage} 집계가 원자료와 다릅니다.")
        print(f"{stage:7}  {counts['P']:2}/50  ({counts['P'] * 2}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    verify(parser.parse_args().results)

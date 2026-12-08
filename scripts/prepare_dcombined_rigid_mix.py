from pathlib import Path
import shutil
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
SOURCE_BEV = ROOT / "datasets" / "new_ds_prepared"
SOURCE_RIGID = ROOT / "datasets" / "dcombined_rigid"
TARGET = ROOT / "datasets" / "dcombined_rigid_mix"
NAMES = {
    0: "longitudinal_crack",
    1: "transverse_crack",
    2: "alligator_crack",
    3: "pothole",
}


def read_label(path):
    if not path.is_file():
        return []
    return [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def class_counts(paths):
    counts = Counter()
    for path in paths:
        for parts in read_label(path):
            counts[int(parts[0])] += 1
    return counts


for split in ("train", "val"):
    for folder in ("images", "labels"):
        target_dir = TARGET / folder / split
        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True)

for split in ("train", "val"):
    for image in sorted((SOURCE_BEV / "images" / split).glob("*.jpg")):
        shutil.copy2(image, TARGET / "images" / split / image.name)
        label = SOURCE_BEV / "labels" / split / f"{image.stem}.txt"
        shutil.copy2(label, TARGET / "labels" / split / label.name)

rigid_label_dir = SOURCE_RIGID / "labels" / "train"
labeled_stems = sorted(path.stem for path in rigid_label_dir.glob("*.txt") if read_label(path))
alligator_stems = [
    stem for stem in labeled_stems if 2 in {int(parts[0]) for parts in read_label(rigid_label_dir / f"{stem}.txt")}
]
val_alligator = alligator_stems[0]
remaining_stems = [stem for stem in labeled_stems if stem != val_alligator]
val_diverse = max(
    remaining_stems,
    key=lambda stem: (
        len({int(parts[0]) for parts in read_label(rigid_label_dir / f"{stem}.txt")}),
        len(read_label(rigid_label_dir / f"{stem}.txt")),
        stem,
    ),
)
val_stems = {val_alligator, val_diverse}

for image in sorted(SOURCE_RIGID.glob("*.jpg")):
    stem = image.stem
    split = "val" if stem in val_stems else "train"
    shutil.copy2(image, TARGET / "images" / split / image.name)
    source_label = rigid_label_dir / f"{stem}.txt"
    target_label = TARGET / "labels" / split / f"{stem}.txt"
    if source_label.is_file():
        shutil.copy2(source_label, target_label)
    else:
        target_label.write_text("", encoding="utf-8")

train_images = sorted((TARGET / "images" / "train").glob("*.jpg"))
val_images = sorted((TARGET / "images" / "val").glob("*.jpg"))
rigid_val_images = [path for path in val_images if path.stem in val_stems]

assert len(train_images) == len(list((TARGET / "labels" / "train").glob("*.txt")))
assert len(val_images) == len(list((TARGET / "labels" / "val").glob("*.txt")))
assert len(rigid_val_images) == 2

train_counts = class_counts((TARGET / "labels" / "train").glob("*.txt"))
val_counts = class_counts((TARGET / "labels" / "val").glob("*.txt"))
rigid_val_counts = class_counts(TARGET / "labels" / "val" / f"{path.stem}.txt" for path in rigid_val_images)
assert all(train_counts[class_id] > 0 for class_id in NAMES)
assert all(val_counts[class_id] > 0 for class_id in NAMES)
assert 2 in rigid_val_counts

(TARGET / "train.txt").write_text(
    "".join(f"datasets/dcombined_rigid_mix/images/train/{path.name}\n" for path in train_images),
    encoding="utf-8",
)
(TARGET / "val.txt").write_text(
    "".join(f"datasets/dcombined_rigid_mix/images/val/{path.name}\n" for path in val_images),
    encoding="utf-8",
)
(TARGET / "rigid_val.txt").write_text(
    "".join(
        f"datasets/dcombined_rigid_mix/images/val/{path.name}\n" for path in rigid_val_images
    ),
    encoding="utf-8",
)

data_yaml = "path: datasets/dcombined_rigid_mix\ntrain: train.txt\nval: val.txt\nnc: 4\nnames:\n"
data_yaml += "".join(f"  {class_id}: {name}\n" for class_id, name in NAMES.items())
(TARGET / "data.yaml").write_text(data_yaml, encoding="utf-8")

eval_yaml = "path: datasets/dcombined_rigid_mix\ntrain: train.txt\nval: rigid_val.txt\nnc: 4\nnames:\n"
eval_yaml += "".join(f"  {class_id}: {name}\n" for class_id, name in NAMES.items())
(TARGET / "data_rigid_eval.yaml").write_text(eval_yaml, encoding="utf-8")

print(f"train_images={len(train_images)} val_images={len(val_images)}")
print(f"train_boxes={dict(sorted(train_counts.items()))}")
print(f"val_boxes={dict(sorted(val_counts.items()))}")
print(f"rigid_val={[path.name for path in rigid_val_images]}")
print(f"rigid_val_boxes={dict(sorted(rigid_val_counts.items()))}")

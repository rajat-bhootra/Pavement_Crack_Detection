# Datasets

The dataset archives are committed under `datasets/*.zip` so a fresh clone can
restore the same layout that the project uses locally.

- `pavement.zip` (~400 MB) is stored with **Git LFS**.
- `new_ds_prepared.zip`, `homographed.zip`, and `campus_dataset.zip` are regular
  git files.

## Restore after cloning

Install Git LFS first (required for `pavement.zip`), then clone normally. If you
already cloned without Git LFS, pull the archive:

```bash
git lfs pull
```

Unzip the archives in place:

```bash
cd datasets
unzip pavement.zip
unzip new_ds_prepared.zip
unzip homographed.zip
unzip campus_dataset.zip
cd ..
```

Or run the helper from the repo root:

```bash
bash scripts/setup_from_clone.sh
```

## Expected layout

```text
datasets/
  pavement/
    data.yaml
    images/train/
    images/val/
    labels/train/
    labels/val/
  new_ds_prepared/
    data.yaml
    images/train/
    images/val/
    labels/train/
    labels/val/
  homographed/
    *.jpg
  campus_dataset/
    *.jpeg
```

## Notes

- Each `data.yaml` omits `path`, so Ultralytics resolves the dataset root from
  the YAML file's own directory. This makes the datasets portable after cloning
  and unzipping anywhere.
- Extract to `datasets/` (the archives contain their own top-level folder, e.g.
  `pavement/`), not into a nested `datasets/datasets/` directory.
- `last.pt` checkpoints and generated training plots/logs are not committed.
- Use only road images and datasets you have the rights to share.

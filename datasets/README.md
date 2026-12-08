# Datasets

Large dataset images/labels and zip archives are intentionally **not committed** to git.

## What is kept in git
- small config/metadata files needed by code (for example `data.yaml` when present)
- tiny fixture images used by tests/demo (if any)

## What is not kept in git
- `datasets/**/images/`
- `datasets/**/labels/`
- dataset archives (`*.zip`)
- large raw/derived local folders

This is enforced by `.gitignore`.

## Local setup

1. Download the dataset zip(s) from the project release/storage location you use (GitHub Release asset, Hugging Face dataset, Drive, etc.).
2. Place zips under `datasets/`.
3. Unzip into the expected folder name.

Example:

```bash
mkdir -p datasets
# download your archive to datasets/pavement.zip
unzip datasets/pavement.zip -d datasets/
```

## Expected layout (example)

```text
datasets/
  pavement/
    data.yaml
    images/train/
    images/val/
    labels/train/
    labels/val/
```

## Notes
- Keep personally collected/private images private unless you have permission to publish them.
- For public demos, use only sample images you are allowed to share.
- Training scripts in `scripts/` expect prepared YOLO-format datasets; adjust `data=` paths as needed.

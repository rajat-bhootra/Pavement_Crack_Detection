# Deployment

## Recommended free public demo: Hugging Face Spaces (Docker, CPU)

This project is heavy (PyTorch + YOLO + MobileSAM). The most practical fully-free option is a single Hugging Face **Docker Space** on the free CPU tier.

### Tradeoffs
- Free and public URL.
- CPU-only: slower inference and cold starts.
- Space may sleep when idle.
- Keep upload limits/rate limits and only expose the needed models.

## One-container model

The backend serves both:
- API: `/api/*`
- stored files: `/files/*`
- built frontend: `/` (when `frontend/dist` exists)

So a single container can host the full demo.

## Required artifacts

Do not commit weights. Provide/download:
- `models/mobile_sam.pt`
- default YOLO checkpoint (`PAVEMENT_DEFAULT_MODEL`), available under `runs/detect/runs/pavement/<model>/weights/best.pt` or mounted path.

Use:

```bash
python scripts/download_models.py --sam
python scripts/download_models.py --yolo-url "<direct-url-to-best.pt>"
```

## Environment

Copy `.env.example` values into Space secrets/variables as needed:

- `PAVEMENT_DEVICE=cpu`
- `PAVEMENT_DEFAULT_MODEL=yolov8n_960_crosscountry90_rigidmix-ft`
- `PAVEMENT_MAX_UPLOAD_MB=10` (recommended for public demo)
- `PAVEMENT_RETENTION_DAYS=1`
- `PAVEMENT_PUBLIC_DEMO=true`
- `PAVEMENT_CORS_ORIGINS=https://<your-space>.hf.space`

## Public demo safeguards

Before making the Space public:
- set low upload size
- keep one analysis at a time / simple queue
- clean old analysis files
- prefer sample images
- avoid exposing sensitive logs or local paths
- monitor abuse/CPU usage

## Local Docker test

```bash
docker build -t pavement-ai .
docker run --rm -p 8000:8000 \
  -e PAVEMENT_DEVICE=cpu \
  -e PAVEMENT_PUBLIC_DEMO=true \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/runs:/app/runs \
  pavement-ai
```

Open http://localhost:8000.

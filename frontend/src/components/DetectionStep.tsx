import { useEffect, useMemo, useState } from "react";
import type { Analysis, Health, ModelSummary } from "../types";
import { api, ApiError } from "../services/api";
import {
  CLASS_OPTIONS,
  classBadge,
  className as classLabel,
  formatNumber,
} from "../lib/format";
import { ImageCard } from "./ImageCard";
import { IconArrowRight, IconCpu, IconPlay } from "./icons";

interface Props {
  analysis: Analysis;
  health: Health | null;
  onAnalysis: (analysis: Analysis) => void;
  onNext: () => void;
  onError: (error: unknown) => void;
}

export function DetectionStep({
  analysis,
  health,
  onAnalysis,
  onNext,
  onError,
}: Props) {
  const existing = analysis.detection;
  const defaults = health?.settings;
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [model, setModel] = useState(existing?.model ?? defaults?.default_model ?? "");
  const [confidence, setConfidence] = useState(existing?.confidence ?? defaults?.confidence ?? 0.25);
  const [iou, setIou] = useState(existing?.iou ?? defaults?.iou ?? 0.7);
  const [imgsz, setImgsz] = useState(existing?.imgsz ?? defaults?.imgsz ?? 960);
  const [device, setDevice] = useState(defaults?.device ?? "auto");
  const [selectedClasses, setSelectedClasses] = useState<number[]>(
    existing?.classes ?? CLASS_OPTIONS.map((option) => option.id),
  );
  const [busy, setBusy] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  useEffect(() => {
    api
      .listModels()
      .then((response) => {
        setModels(response.models);
        setModel((current) => {
          if (current) return current;
          const fallback = response.models.find((item) => item.has_checkpoint);
          return response.default ?? fallback?.id ?? "";
        });
      })
      .catch((error) => onError(error));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const availableModels = useMemo(
    () => models.filter((item) => item.has_checkpoint),
    [models],
  );

  const allSelected = selectedClasses.length === CLASS_OPTIONS.length;

  const toggleClass = (id: number) => {
    setSelectedClasses((current) =>
      current.includes(id) ? current.filter((value) => value !== id) : [...current, id].sort(),
    );
  };

  const run = async () => {
    setLocalError(null);
    if (!model) {
      setLocalError("Select a model with an available checkpoint.");
      return;
    }
    if (selectedClasses.length === 0) {
      setLocalError("Select at least one damage class.");
      return;
    }
    setBusy(true);
    try {
      await api.detect(analysis.analysis_id, {
        model,
        confidence,
        iou,
        imgsz,
        classes: allSelected ? null : selectedClasses,
        device: device === "auto" ? undefined : device,
      });
      const fresh = await api.getAnalysis(analysis.analysis_id);
      onAnalysis(fresh);
    } catch (error) {
      if (error instanceof ApiError) setLocalError(error.message);
      onError(error);
    } finally {
      setBusy(false);
    }
  };

  const detection = analysis.detection;
  const hasDetections = (detection?.count ?? 0) > 0;

  return (
    <div className="stack">
      <div className="card">
        <div className="card-head">
          <div>
            <h2>Detect damage with YOLOv8</h2>
          </div>
          {detection && (
            <span className={`badge ${hasDetections ? "badge-success" : "badge-warning"}`}>
              {detection.count} detection{detection.count === 1 ? "" : "s"}
            </span>
          )}
        </div>
        <div className="card-body stack">
          <div className="form-grid cols-2">
            <div className="field">
              <label htmlFor="model">Model</label>
              <select
                id="model"
                className="select"
                value={model}
                onChange={(event) => setModel(event.target.value)}
              >
                {availableModels.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.name}
                    {item.val_map50_95 != null
                      ? ` · mAP50-95 ${item.val_map50_95.toFixed(3)}`
                      : ""}
                    {item.is_default ? " (default)" : ""}
                  </option>
                ))}
                {availableModels.length === 0 && <option value="">No models found</option>}
              </select>
              <span className="hint">
                {availableModels.length} model{availableModels.length === 1 ? "" : "s"} with a
                usable checkpoint
              </span>
            </div>

            <div className="field">
              <label htmlFor="device">Device</label>
              <select
                id="device"
                className="select"
                value={device}
                onChange={(event) => setDevice(event.target.value)}
              >
                <option value="auto">Automatic (CUDA when available)</option>
                <option value="cuda:0" disabled={!health?.device.cuda_available}>
                  CUDA GPU
                </option>
                <option value="cpu">CPU</option>
              </select>
              <span className="hint">{health?.device.device_description ?? "Device status unavailable"}</span>
            </div>

            <div className="field">
              <label htmlFor="confidence">
                Confidence threshold · {confidence.toFixed(2)}
              </label>
              <input
                id="confidence"
                type="range"
                min="0.05"
                max="0.95"
                step="0.05"
                value={confidence}
                onChange={(event) => setConfidence(Number(event.target.value))}
              />
              <span className="hint">Lower values find more damage but add false positives.</span>
            </div>

            <div className="field">
              <label htmlFor="iou">NMS IoU threshold · {iou.toFixed(2)}</label>
              <input
                id="iou"
                type="range"
                min="0.1"
                max="0.95"
                step="0.05"
                value={iou}
                onChange={(event) => setIou(Number(event.target.value))}
              />
              <span className="hint">Controls overlap suppression between boxes.</span>
            </div>

            <div className="field">
              <label htmlFor="imgsz">Inference size (px)</label>
              <select
                id="imgsz"
                className="select"
                value={imgsz}
                onChange={(event) => setImgsz(Number(event.target.value))}
              >
                <option value={640}>640</option>
                <option value={960}>960</option>
                <option value={1280}>1280</option>
              </select>
                <span className="hint">
                  YOLO input size; the overlay stays at the BEV resolution. Larger
                  sizes cost more VRAM.
                </span>

            </div>

            <div className="field">
              <label>Damage classes</label>
              <div className="checkbox-grid">
                {CLASS_OPTIONS.map((option) => (
                  <label key={option.id} className="checkbox">
                    <input
                      type="checkbox"
                      checked={selectedClasses.includes(option.id)}
                      onChange={() => toggleClass(option.id)}
                    />
                    <span>{option.name}</span>
                  </label>
                ))}
              </div>
            </div>
          </div>

          {localError && <div className="alert alert-error">{localError}</div>}

          <div className="row between">
            <div className="tiny muted">
              <IconCpu width={13} height={13} /> {health?.device.selected_device ?? "auto"} ·{" "}
              {health?.device.torch_version ?? "torch"} · CUDA{" "}
              {health?.device.cuda_available ? "available" : "unavailable"}
            </div>
            <button type="button" className="btn btn-primary" onClick={run} disabled={busy}>
              {busy ? <span className="spinner light" /> : <IconPlay />}
              {busy ? "Running inference…" : detection ? "Re-run detection" : "Run detection"}
            </button>
          </div>
        </div>
      </div>

      {detection && (
        <div className="card">
          <div className="card-head">
            <div>
              <h2>Detection results</h2>
              <div className="sub">
                {detection.model_display_name} · {detection.count} detection
                {detection.count === 1 ? "" : "s"} · {formatNumber(detection.inference_time_s, 2)} s
              </div>
            </div>
            <span className="badge badge-neutral">
              imgsz {detection.imgsz} · IoU {detection.iou.toFixed(2)} · conf{" "}
              {detection.confidence.toFixed(2)}
            </span>
          </div>
          <div className="card-body stack">
            {!hasDetections && (
              <div className="alert alert-warning">
                <div>
                  <strong>No damage detected.</strong>{" "}
                  {detection.message ??
                    "Try a lower confidence threshold, a different model, or a larger inference size."}
                </div>
              </div>
            )}

            <div className="split">
              <ImageCard
                title="YOLO detections"
                src={detection.annotated_url}
              />
              <div className="stack">
                <div>
                  <div className="section-title">Class breakdown</div>
                  {hasDetections ? (
                    <div className="stack" style={{ gap: 6 }}>
                      {Object.entries(
                        detection.detections.reduce<Record<string, number>>((acc, item) => {
                          const key = classLabel(item.class_id, item.class_name);
                          acc[key] = (acc[key] ?? 0) + 1;
                          return acc;
                        }, {}),
                      ).map(([label, count]) => (
                        <div key={label} className="row between">
                          <span>{label}</span>
                          <span className="badge badge-neutral">{count}</span>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="muted">No classes detected.</div>
                  )}
                </div>
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={onNext}
                  disabled={!hasDetections}
                >
                  <IconArrowRight /> Continue to segmentation
                </button>
              </div>
            </div>

            {hasDetections && (
              <div className="table-wrap">
                <table className="table">
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>Class</th>
                      <th>Confidence</th>
                      <th>Box (x1, y1, x2, y2)</th>
                      <th>Size</th>
                    </tr>
                  </thead>
                  <tbody>
                    {detection.detections.map((item) => (
                      <tr key={item.detection_id}>
                        <td>#{item.detection_id}</td>
                        <td>
                          <span className={`badge ${classBadge(item.class_id)}`}>
                            {classLabel(item.class_id, item.class_name)}
                          </span>
                        </td>
                        <td>{formatNumber(item.confidence, 3)}</td>
                        <td className="mono tiny">
                          {item.x1.toFixed(0)}, {item.y1.toFixed(0)}, {item.x2.toFixed(0)},{" "}
                          {item.y2.toFixed(0)}
                        </td>
                        <td className="tiny">
                          {item.yolo_bbox_width_px.toFixed(0)} ×{" "}
                          {item.yolo_bbox_height_px.toFixed(0)} px
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

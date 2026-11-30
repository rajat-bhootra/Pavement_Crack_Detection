import { useEffect, useState } from "react";
import type { Health, ModelSummary } from "../types";
import { api } from "../services/api";
import { formatNumber } from "../lib/format";
import { IconCpu, IconCube, IconLayers, IconReset } from "./icons";

interface Props {
  health: Health | null;
  onError: (error: unknown) => void;
}

export function ModelInfoView({ health, onError }: Props) {
  const [models, setModels] = useState<ModelSummary[] | null>(null);
  const [defaultModel, setDefaultModel] = useState<string>("");

  const load = () => {
    api
      .listModels()
      .then((response) => {
        setModels(response.models);
        setDefaultModel(response.default);
      })
      .catch((error) => {
        onError(error);
        setModels([]);
      });
  };

  useEffect(() => {
    load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const available = (models ?? []).filter((model) => model.has_checkpoint);
  const missing = (models ?? []).filter((model) => !model.has_checkpoint);
  const defaultModelName =
    models?.find((model) => model.id === defaultModel)?.name ?? defaultModel;

  return (
    <div className="stack">
      <div className="card">
        <div className="card-head">
          <div>
            <h2>Runtime status</h2>
            <div className="sub">
              Live device, CUDA and segmentation model information from the backend.
            </div>
          </div>
          <button type="button" className="btn btn-secondary btn-sm" onClick={load}>
            <IconReset /> Refresh
          </button>
        </div>
        <div className="card-body">
          <div className="summary-grid">
            <div className="summary-card">
              <span>
                <IconCpu width={13} height={13} /> Device
              </span>
              <strong>{health?.device.device_description ?? "Unavailable"}</strong>
              <span className="tiny muted">
                Selected: {health?.device.selected_device ?? "—"} · torch{" "}
                {health?.device.torch_version ?? "—"}
              </span>
            </div>
            <div className="summary-card">
              <span>CUDA</span>
              <strong>{health?.device.cuda_available ? "Available" : "Unavailable"}</strong>
              <span className="tiny muted">
                {health?.device.cuda_available
                  ? `CUDA ${health.device.cuda_version ?? "—"}${
                      health.device.gpu_name ? ` · ${health.device.gpu_name}` : ""
                    }`
                  : "Running on CPU"}
              </span>
            </div>
            <div className="summary-card">
              <span>
                <IconLayers width={13} height={13} /> MobileSAM
              </span>
              <strong>
                {health?.sam.loaded
                  ? "Loaded"
                  : health?.sam.checkpoint_present
                    ? "Ready"
                    : "Missing"}
              </strong>
              <span className="tiny muted">
                {health?.sam.model_type ?? "vit_t"} ·{" "}
                {health?.sam.checkpoint_present ? "checkpoint present" : "no checkpoint"}
              </span>
            </div>
            <div className="summary-card">
              <span>
                <IconCube width={13} height={13} /> Models
              </span>
              <strong>{health?.models.available ?? available.length}</strong>
              <span className="tiny muted">
                {health?.models.count ?? models?.length ?? 0} directories · default{" "}
                {defaultModelName || health?.models.default || "—"}
              </span>
            </div>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-head">
          <div>
            <h2>YOLO checkpoints</h2>
            <div className="sub">
              Only models with a <span className="mono">best.pt</span> or{" "}
              <span className="mono">last.pt</span> can run. One model is kept in GPU
              memory at a time.
            </div>
          </div>
          <span className="badge badge-success">{available.length} available</span>
        </div>
        <div className="card-body">
          {models === null ? (
            <div className="loading-block">
              <span className="spinner" /> Discovering checkpoints…
            </div>
          ) : available.length === 0 ? (
            <div className="alert alert-error">No usable YOLO checkpoints were found.</div>
          ) : (
            <div className="model-grid">
              {available.map((model) => (
                <div key={model.id} className="model-card">
                  <div className="row between">
                    <strong className="truncate" title={model.id}>
                      {model.name}
                    </strong>
                    {model.is_default && <span className="badge badge-blue">default</span>}
                  </div>
                  <dl className="kv compact">
                    <dt>Checkpoint</dt>
                    <dd className="mono">{model.checkpoint_file ?? "—"}</dd>
                    <dt>Training size</dt>
                    <dd>{model.imgsz ?? "—"} px</dd>
                    <dt>Epochs</dt>
                    <dd>{model.epochs ?? "—"}</dd>
                    <dt>Best mAP50-95</dt>
                    <dd>{formatNumber(model.val_map50_95, 3)}</dd>
                  </dl>
                </div>
              ))}
            </div>
          )}

          {missing.length > 0 && (
            <div className="alert alert-info" style={{ marginTop: 14 }}>
              <div>
                {missing.length} training director{missing.length === 1 ? "y" : "ies"} have
                no checkpoint and are hidden from detection:{" "}
                <span className="mono tiny">
                  {missing
                    .slice(0, 6)
                    .map((model) => model.name)
                    .join(", ")}
                  {missing.length > 6 ? ", …" : ""}
                </span>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

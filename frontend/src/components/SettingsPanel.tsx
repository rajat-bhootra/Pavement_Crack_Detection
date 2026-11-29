import { useEffect, useState } from "react";
import type { ModelSummary, Settings, SettingsResponse } from "../types";
import { api, ApiError } from "../services/api";
import { formatBytes } from "../lib/format";
import { IconCheck, IconReset } from "./icons";

interface Props {
  onSaved: (settings: Settings) => void;
  onError: (error: unknown) => void;
}

const DEFAULTS: Settings = {
  default_model: "",
  confidence: 0.25,
  iou: 0.7,
  imgsz: 960,
  device: "auto",
  output_width: 1000,
  output_height: 1000,
  max_upload_bytes: 25 * 1024 * 1024,
  retention_days: 30,
};

export function SettingsPanel({ onSaved, onError }: Props) {
  const [settings, setSettings] = useState<Settings>(DEFAULTS);
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  const apply = (response: SettingsResponse) => {
    setSettings(response.settings);
    setModels(response.models);
  };

  useEffect(() => {
    api
      .getSettings()
      .then(apply)
      .catch((error) => {
        onError(error);
        setLocalError(error instanceof Error ? error.message : "Could not load settings");
      })
      .finally(() => setLoading(false));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const update = <K extends keyof Settings>(key: K, value: Settings[K]) => {
    setSaved(false);
    setSettings((current) => ({ ...current, [key]: value }));
  };

  const save = async () => {
    setSaving(true);
    setLocalError(null);
    setSaved(false);
    try {
      const response = await api.updateSettings({
        default_model: settings.default_model,
        confidence: settings.confidence,
        iou: settings.iou,
        imgsz: settings.imgsz,
        device: settings.device,
        output_width: settings.output_width,
        output_height: settings.output_height,
        retention_days: settings.retention_days,
      });
      setSettings(response.settings);
      setSaved(true);
      onSaved(response.settings);
    } catch (error) {
      if (error instanceof ApiError) setLocalError(error.message);
      onError(error);
    } finally {
      setSaving(false);
    }
  };

  const availableModels = models.filter((model) => model.has_checkpoint);

  return (
    <div className="card">
      <div className="card-head">
        <div>
          <h2>Settings</h2>
        </div>
        {saved && (
          <span className="badge badge-success">
            <IconCheck width={12} height={12} /> Saved
          </span>
        )}
      </div>
      <div className="card-body stack">
        {loading ? (
          <div className="loading-block">
            <span className="spinner" /> Loading settings…
          </div>
        ) : (
          <>
            <div className="form-grid cols-2">
              <div className="field">
                <label htmlFor="default-model">Default YOLO model</label>
                <select
                  id="default-model"
                  className="select"
                  value={settings.default_model}
                  onChange={(event) => update("default_model", event.target.value)}
                >
                  {availableModels.map((model) => (
                    <option key={model.id} value={model.id}>
                      {model.name}
                    </option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label htmlFor="default-device">Default device</label>
                <select
                  id="default-device"
                  className="select"
                  value={settings.device}
                  onChange={(event) => update("device", event.target.value)}
                >
                  <option value="auto">Automatic</option>
                  <option value="cuda:0">CUDA GPU</option>
                  <option value="cpu">CPU</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="default-confidence">
                  Default confidence · {settings.confidence.toFixed(2)}
                </label>
                <input
                  id="default-confidence"
                  type="range"
                  min="0.05"
                  max="0.95"
                  step="0.05"
                  value={settings.confidence}
                  onChange={(event) => update("confidence", Number(event.target.value))}
                />
              </div>
              <div className="field">
                <label htmlFor="default-iou">Default NMS IoU · {settings.iou.toFixed(2)}</label>
                <input
                  id="default-iou"
                  type="range"
                  min="0.1"
                  max="0.95"
                  step="0.05"
                  value={settings.iou}
                  onChange={(event) => update("iou", Number(event.target.value))}
                />
              </div>
              <div className="field">
                <label htmlFor="default-imgsz">Default inference size (px)</label>
                <select
                  id="default-imgsz"
                  className="select"
                  value={settings.imgsz}
                  onChange={(event) => update("imgsz", Number(event.target.value))}
                >
                  <option value={640}>640</option>
                  <option value={960}>960</option>
                  <option value={1280}>1280</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="retention">Retention (days)</label>
                <input
                  id="retention"
                  className="input"
                  type="number"
                  min={0}
                  max={3650}
                  value={settings.retention_days}
                  onChange={(event) => update("retention_days", Number(event.target.value))}
                />
                <span className="hint">0 disables automatic cleanup</span>
              </div>
              <div className="field">
                <label>Default BEV output width (px)</label>
                <input
                  className="input"
                  type="number"
                  min={64}
                  max={3000}
                  value={settings.output_width}
                  onChange={(event) => update("output_width", Number(event.target.value))}
                />
              </div>
              <div className="field">
                <label>Default BEV output height (px)</label>
                <input
                  className="input"
                  type="number"
                  min={64}
                  max={3000}
                  value={settings.output_height}
                  onChange={(event) => update("output_height", Number(event.target.value))}
                />
                <span className="hint">
                  Derived from physical aspect ratio when both dimensions are supplied.
                </span>
              </div>
            </div>

            {localError && <div className="alert alert-error">{localError}</div>}

            <div className="row between">
              <button
                type="button"
                className="btn btn-ghost"
                onClick={() => {
                  setSettings(DEFAULTS);
                  setSaved(false);
                }}
              >
                <IconReset /> Reset form to defaults
              </button>
              <button type="button" className="btn btn-primary" onClick={save} disabled={saving}>
                {saving ? <span className="spinner light" /> : <IconCheck />}
                {saving ? "Saving…" : "Save settings"}
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  );
}

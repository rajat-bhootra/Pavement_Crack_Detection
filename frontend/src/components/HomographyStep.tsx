import { useMemo, useState } from "react";
import type { Analysis, AutomaticResult, Point } from "../types";
import { api, ApiError, fileUrl } from "../services/api";
import { ImageCard } from "./ImageCard";
import { ManualPointSelector } from "./ManualPointSelector";
import { IconArrowRight, IconPlay, IconTarget } from "./icons";

interface Props {
  analysis: Analysis;
  onAnalysis: (analysis: Analysis) => void;
  onNext: () => void;
  onError: (error: unknown) => void;
}

type Method = "manual" | "automatic";

const CORNER_LABELS = ["P1 (top-left)", "P2 (top-right)", "P3 (bottom-right)", "P4 (bottom-left)"];

function toNumber(value: string): number | null {
  if (value.trim() === "") return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : null;
}

function toFiniteNumber(value: string): number | null {
  if (value.trim() === "") return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function validationErrors(error: unknown): string[] {
  if (error instanceof ApiError) {
    const details = error.details as { errors?: string[] } | undefined;
    if (details?.errors) return details.errors;
  }
  return [];
}

export function HomographyStep({ analysis, onAnalysis, onNext, onError }: Props) {
  const existing = analysis.homography;
  const [method, setMethod] = useState<Method>(
    existing?.method === "automatic" ? "automatic" : "manual",
  );
  const [points, setPoints] = useState<Point[]>(
    (existing?.corners ?? []).map((corner) => ({ x: corner[0], y: corner[1] })),
  );
  const [width, setWidth] = useState<string>(
    existing?.physical_width_m != null ? String(existing.physical_width_m) : "",
  );
  const [length, setLength] = useState<string>(
    existing?.physical_length_m != null ? String(existing.physical_length_m) : "",
  );
  const [outputWidth, setOutputWidth] = useState<string>(
    existing?.bev_width != null ? String(existing.bev_width) : "1000",
  );
  const [outputHeight, setOutputHeight] = useState<string>(
    existing?.bev_height != null ? String(existing.bev_height) : "1000",
  );
  const [busy, setBusy] = useState(false);
  const [autoBusy, setAutoBusy] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);
  const [autoResult, setAutoResult] = useState<AutomaticResult | null>(null);
  const [roiTop, setRoiTop] = useState("0.25");
  const [contrast, setContrast] = useState("35");
  const [sMax, setSMax] = useState("60");
  const [vMin, setVMin] = useState("90");
  const [dashIndex, setDashIndex] = useState("2");
  const [inset, setInset] = useState("0");
  const [maxAsym, setMaxAsym] = useState("1.8");

  const physicalWidth = useMemo(() => toNumber(width), [width]);
  const physicalLength = useMemo(() => toNumber(length), [length]);
  const calibrated = physicalWidth != null && physicalLength != null;

  const payload = () => ({
    physical_width_m: physicalWidth,
    physical_length_m: physicalLength,
    output_width: toNumber(outputWidth),
    output_height: toNumber(outputHeight),
  });

  const automaticPayload = () => ({
    roi_top: toNumber(roiTop) ?? 0.25,
    contrast: toNumber(contrast) ?? 35,
    s_max: toNumber(sMax) ?? 60,
    v_min: toNumber(vMin) ?? 90,
    dash_index: Math.round(toNumber(dashIndex) ?? 2),
    inset: toFiniteNumber(inset) ?? 0,
    max_asym: toNumber(maxAsym) ?? 1.8,
  });

  const refresh = async () => {
    const fresh = await api.getAnalysis(analysis.analysis_id);
    onAnalysis(fresh);
    return fresh;
  };

  const generateManual = async () => {
    setLocalError(null);
    if (points.length !== 4) {
      setLocalError("Select exactly four corners before generating the BEV.");
      return;
    }
    setBusy(true);
    try {
      await api.manual(analysis.analysis_id, { points, ...payload() });
      await refresh();
      onNext();
    } catch (error) {
      const errors = validationErrors(error);
      setLocalError(
        errors.length
          ? errors.join(" ")
          : error instanceof Error
            ? error.message
            : "Homography failed",
      );
      onError(error);
    } finally {
      setBusy(false);
    }
  };

  const runAutomatic = async (force = false) => {
    setLocalError(null);
    setAutoBusy(true);
    try {
      const result = await api.automatic(analysis.analysis_id, {
        force,
        ...payload(),
        ...automaticPayload(),
      });
      setAutoResult(result);
      if (result.bev_url) {
        await refresh();
      }
    } catch (error) {
      setLocalError(error instanceof Error ? error.message : "Automatic homography failed");
      onError(error);
    } finally {
      setAutoBusy(false);
    }
  };

  const useAutomaticCorners = () => {
    if (!autoResult?.corners) return;
    setPoints(autoResult.corners.map((corner) => ({ x: corner[0], y: corner[1] })));
    setMethod("manual");
  };

  return (
    <div className="stack">
      <div className="card">
        <div className="card-head">
          <div>
            <h2>Choose a homography method</h2>
          </div>
        </div>
        <div className="card-body stack">
          <div className="method-grid">
            <button
              type="button"
              className={`method-card ${method === "manual" ? "selected" : ""}`}
              onClick={() => setMethod("manual")}
            >
              <h3>
                <IconTarget width={15} height={15} /> Manual four-point selection
              </h3>
              <p>
                Click the four road corners in order. Supports zoom, pan and
                repositioning. Works on any resolution.
              </p>
            </button>
            <button
              type="button"
              className={`method-card ${method === "automatic" ? "selected" : ""}`}
              onClick={() => setMethod("automatic")}
            >
              <h3>
                <IconPlay width={15} height={15} /> Automatic lane detection
              </h3>
              <p>
                Finds the lane boundaries from white paint, snaps to the inner
                edges, and warps only the driving lane.
              </p>
            </button>
          </div>

          <div>
            <div className="section-title">Physical calibration (optional)</div>
            <div className="form-grid cols-3">
              <div className="field">
                <label htmlFor="phys-width">Real-world width (m)</label>
                <input
                  id="phys-width"
                  className="input"
                  type="number"
                  min="0"
                  step="0.01"
                  placeholder="e.g. 3.5"
                  value={width}
                  onChange={(event) => setWidth(event.target.value)}
                />
                <span className="hint">Across the selected road region</span>
              </div>
              <div className="field">
                <label htmlFor="phys-length">Real-world length (m)</label>
                <input
                  id="phys-length"
                  className="input"
                  type="number"
                  min="0"
                  step="0.01"
                  placeholder="e.g. 10"
                  value={length}
                  onChange={(event) => setLength(event.target.value)}
                />
                <span className="hint">Along the selected road region</span>
              </div>
              <div className="field">
                <label>Output resolution (px)</label>
                <div className="row" style={{ gap: 8 }}>
                  <input
                    className="input"
                    type="number"
                    min="64"
                    max="3000"
                    value={outputWidth}
                    onChange={(event) => setOutputWidth(event.target.value)}
                    aria-label="Output width"
                  />
                  <span className="muted">×</span>
                  <input
                    className="input"
                    type="number"
                    min="64"
                    max="3000"
                    value={outputHeight}
                    onChange={(event) => setOutputHeight(event.target.value)}
                    aria-label="Output height"
                  />
                </div>
              </div>
            </div>
          </div>

          {localError && <div className="alert alert-error">{localError}</div>}
        </div>
      </div>

      {method === "manual" && (
        <div className="card">
          <div className="card-head">
            <div>
              <h2>Select four road corners</h2>
              <div className="sub">
                Click P1 (top-left), P2 (top-right), P3 (bottom-right), P4
                (bottom-left). Drag points to fine-tune.
              </div>
            </div>
            <span className="badge badge-neutral">
              {analysis.image_width} × {analysis.image_height} px
            </span>
          </div>
          <div className="card-body stack">
            <ManualPointSelector
              imageUrl={fileUrl(analysis.original_url)}
              points={points}
              onChange={setPoints}
              onReset={() => setPoints([])}
            />
            <div className="row end">
              <button
                type="button"
                className="btn btn-primary"
                onClick={generateManual}
                disabled={busy || points.length !== 4}
              >
                {busy ? <span className="spinner light" /> : <IconArrowRight />}
                {busy ? "Generating BEV…" : "Generate bird's-eye view"}
              </button>
            </div>
          </div>
        </div>
      )}

      {method === "automatic" && (
        <div className="card">
          <div className="card-head">
            <div>
              <h2>Automatic lane detection</h2>
              <div className="sub">
                The result is reviewed before it is used. Low confidence never
                silently produces a BEV.
              </div>
            </div>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => runAutomatic(false)}
              disabled={autoBusy}
            >
              {autoBusy ? <span className="spinner light" /> : <IconPlay />}
              {autoBusy ? "Detecting…" : "Detect automatically"}
            </button>
          </div>
          <div className="card-body stack">
            <div className="section-title">Detection tuning</div>
            <div className="form-grid cols-3">
              <div className="field">
                <label htmlFor="roi-top">Horizon / ROI top</label>
                <input
                  id="roi-top"
                  className="input"
                  type="number"
                  min="0.05"
                  max="0.60"
                  step="0.01"
                  value={roiTop}
                  onChange={(event) => setRoiTop(event.target.value)}
                />
                <span className="hint">Fraction of image height ignored above the road.</span>
              </div>
              <div className="field">
                <label htmlFor="contrast">Paint contrast</label>
                <input
                  id="contrast"
                  className="input"
                  type="number"
                  min="5"
                  max="150"
                  step="1"
                  value={contrast}
                  onChange={(event) => setContrast(event.target.value)}
                />
                <span className="hint">Raise if grass or shadows are mistaken for paint.</span>
              </div>
              <div className="field">
                <label htmlFor="v-min">Minimum brightness</label>
                <input
                  id="v-min"
                  className="input"
                  type="number"
                  min="0"
                  max="255"
                  step="1"
                  value={vMin}
                  onChange={(event) => setVMin(event.target.value)}
                />
                <span className="hint">Lower for dusk or shaded roads.</span>
              </div>
              <div className="field">
                <label htmlFor="s-max">Maximum saturation</label>
                <input
                  id="s-max"
                  className="input"
                  type="number"
                  min="0"
                  max="255"
                  step="1"
                  value={sMax}
                  onChange={(event) => setSMax(event.target.value)}
                />
                <span className="hint">Keeps green grass out of the paint mask.</span>
              </div>
              <div className="field">
                <label htmlFor="dash-index">Top-edge dash index</label>
                <input
                  id="dash-index"
                  className="input"
                  type="number"
                  min="1"
                  max="20"
                  step="1"
                  value={dashIndex}
                  onChange={(event) => setDashIndex(event.target.value)}
                />
                <span className="hint">The top edge is placed at the end of this dash.</span>
              </div>
              <div className="field">
                <label htmlFor="inset">Edge inset</label>
                <input
                  id="inset"
                  className="input"
                  type="number"
                  min="0"
                  max="0.25"
                  step="0.01"
                  value={inset}
                  onChange={(event) => setInset(event.target.value)}
                />
                <span className="hint">0 keeps the sides exactly on the inner paint edge.</span>
              </div>
              <div className="field">
                <label htmlFor="max-asym">Max side asymmetry</label>
                <input
                  id="max-asym"
                  className="input"
                  type="number"
                  min="1"
                  max="5"
                  step="0.1"
                  value={maxAsym}
                  onChange={(event) => setMaxAsym(event.target.value)}
                />
                <span className="hint">Drops a neighbouring lane's line when much wider.</span>
              </div>
            </div>
            {autoResult && (
              <>
                <div
                  className={`alert ${
                    autoResult.status === "success"
                      ? "alert-success"
                      : autoResult.status === "low_confidence"
                        ? "alert-warning"
                        : "alert-error"
                  }`}
                >
                  <div>
                    <strong>
                      Status: {autoResult.status.replace("_", " ")}
                      {autoResult.confidence != null &&
                        ` · confidence ${autoResult.confidence.toFixed(2)}`}
                    </strong>
                    {autoResult.reason && <div>{autoResult.reason}</div>}
                    {autoResult.guide && (
                      <div>
                        Left {autoResult.guide.left_line?.type ?? "n/a"} · Right{" "}
                        {autoResult.guide.right_line?.type ?? "n/a"} · y{" "}
                        {autoResult.guide.y_top ?? "–"}–{autoResult.guide.y_bot ?? "–"}
                      </div>
                    )}
                  </div>
                </div>
                {autoResult.corners && (
                  <div>
                    <div className="section-title">Detected corners (original pixels)</div>
                    <dl className="kv">
                      {autoResult.corners.map((corner, index) => (
                        <div key={CORNER_LABELS[index]} style={{ display: "contents" }}>
                          <dt>{CORNER_LABELS[index]}</dt>
                          <dd>
                            ({corner[0].toFixed(1)}, {corner[1].toFixed(1)})
                          </dd>
                        </div>
                      ))}
                    </dl>
                  </div>
                )}
                <ImageCard
                  title="Automatic detection review"
                  src={autoResult.preview_url}
                  subtitle="Blue/red sides are the fitted lane boundaries; green is the accepted trapezium."
                />
                {autoResult.debug_url && (
                  <ImageCard
                    title="Raw lane detection"
                    src={autoResult.debug_url}
                    subtitle="The detected boundaries and trapezium drawn on the original frame."
                  />
                )}
                {autoResult.mask_url && (
                  <ImageCard
                    title="White-paint mask"
                    src={autoResult.mask_url}
                    subtitle="Check this first if detection misbehaves: is the paint visible?"
                  />
                )}
                {!autoResult.bev_url && (
                  <div className="row">
                    {autoResult.corners && (
                      <>
                        <button
                          type="button"
                          className="btn btn-secondary"
                          onClick={useAutomaticCorners}
                        >
                          Use these corners in manual mode
                        </button>
                        <button
                          type="button"
                          className="btn btn-primary"
                          onClick={() => runAutomatic(true)}
                          disabled={autoBusy}
                        >
                          Generate anyway (force)
                        </button>
                      </>
                    )}
                    <button
                      type="button"
                      className="btn btn-ghost"
                      onClick={() => setMethod("manual")}
                    >
                      Switch to manual selection
                    </button>
                  </div>
                )}
                {autoResult.bev_url && (
                  <div className="row between">
                    <div className="tiny muted">
                      Review the corners and images above before continuing.
                    </div>
                    <button type="button" className="btn btn-primary" onClick={onNext}>
                      <IconArrowRight /> Continue to bird's-eye view
                    </button>
                  </div>
                )}
              </>
            )}
            {!autoResult && (
              <div className="alert alert-info">
                Run automatic detection to see the detected lane boundaries and
                proposed trapezium. If it fails or is uncertain, switch to manual.
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

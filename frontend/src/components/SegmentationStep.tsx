import { useState } from "react";
import type { Analysis, SegmentationItem } from "../types";
import { api, ApiError, fileUrl } from "../services/api";
import {
  classBadge,
  className as classLabel,
  formatArea,
  formatMeters,
  formatMillimetres,
  formatNumber,
  formatPercent,
  formatPx,
} from "../lib/format";
import { ImageCard } from "./ImageCard";
import { IconArrowRight, IconLayers } from "./icons";

interface Props {
  analysis: Analysis;
  onAnalysis: (analysis: Analysis) => void;
  onNext: () => void;
  onError: (error: unknown) => void;
}

function metricRows(item: SegmentationItem): { label: string; value: string }[] {
  const measurement = item.measurement;
  if (!measurement) return [];
  const calibrated = measurement.calibration_status === "calibrated";
  const meaningfulLength = measurement.emphasis?.length_meaningful ?? false;
  const rows: { label: string; value: string }[] = [];

  if (meaningfulLength) {
    rows.push({
      label: "Main path length",
      value: calibrated
        ? formatMeters(measurement.physical_main_path_m ?? measurement.physical_length_m)
        : formatPx(measurement.main_path_length_px ?? measurement.skeleton_length_px),
    });
    rows.push({
      label: "Total network length",
      value: calibrated
        ? formatMeters(measurement.physical_network_length_m)
        : formatPx(measurement.network_length_px ?? measurement.skeleton_length_px),
    });
    rows.push({
      label: "Pruned network length",
      value: calibrated
        ? formatMeters(measurement.physical_pruned_network_length_m)
        : formatPx(measurement.pruned_network_length_px),
    });
    rows.push({
      label: "Mean width",
      value: calibrated
        ? formatMillimetres(measurement.physical_mean_width_mm)
        : formatPx(measurement.mean_width_px),
    });
    rows.push({
      label: "p95 width",
      value: calibrated
        ? formatMillimetres(measurement.physical_p95_width_mm)
        : formatPx(measurement.p95_width_px),
    });
    rows.push({
      label: "Branches / junctions",
      value: `${measurement.branch_count ?? "—"} / ${measurement.junction_pixels ?? "—"}`,
    });
  } else {
    rows.push({
      label: "Area",
      value: calibrated
        ? formatArea(measurement.physical_area_m2)
        : formatPx(measurement.mask_area_px),
    });
    rows.push({
      label: "Bounding box",
      value: calibrated
        ? `${formatNumber(measurement.physical_bbox_width_m, 2)} × ${formatNumber(
            measurement.physical_bbox_height_m,
            2,
          )} m`
        : `${formatNumber(measurement.bbox_width_px, 0)} × ${formatNumber(
            measurement.bbox_height_px,
            0,
          )} px`,
    });
  }

  rows.push({
    label: "Mask coverage in box",
    value: formatPercent(measurement.coverage_ratio_in_yolo_box, 1),
  });
  rows.push({
    label: "Connected components",
    value: String(measurement.connected_components ?? "—"),
  });
  return rows;
}

export function SegmentationStep({ analysis, onAnalysis, onNext, onError }: Props) {
  const detections = analysis.detection?.detections ?? [];
  const existing = analysis.segmentation;
  const [selected, setSelected] = useState<number[]>(
    existing?.items.map((item) => item.detection_id) ?? detections.map((item) => item.detection_id),
  );
  const [busy, setBusy] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  const toggle = (id: number) => {
    setSelected((current) =>
      current.includes(id) ? current.filter((value) => value !== id) : [...current, id],
    );
  };

  const run = async () => {
    setLocalError(null);
    if (selected.length === 0) {
      setLocalError("Select at least one detection to segment.");
      return;
    }
    setBusy(true);
    try {
      await api.segment(analysis.analysis_id, {
        detection_ids: selected.length === detections.length ? null : selected,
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

  const segmentation = analysis.segmentation;
  const successes = segmentation?.items.filter((item) => item.status === "success") ?? [];

  return (
    <div className="stack">
      <div className="card">
        <div className="card-head">
          <div>
            <h2>Segment damage with MobileSAM</h2>
          </div>
          {segmentation && (
            <span className="badge badge-neutral">
              {segmentation.successes}/{segmentation.attempted} segmented
            </span>
          )}
        </div>
        <div className="card-body stack">
          <div className="section-title">Detections to segment</div>
          <div className="selection-grid">
            {detections.map((item) => (
              <label
                key={item.detection_id}
                className={`selection-item ${selected.includes(item.detection_id) ? "selected" : ""}`}
              >
                <input
                  type="checkbox"
                  checked={selected.includes(item.detection_id)}
                  onChange={() => toggle(item.detection_id)}
                />
                <span className={`badge ${classBadge(item.class_id)}`}>
                  #{item.detection_id}
                </span>
                <span>{classLabel(item.class_id, item.class_name)}</span>
                <span className="muted tiny">{formatNumber(item.confidence, 2)}</span>
              </label>
            ))}
          </div>

          {localError && <div className="alert alert-error">{localError}</div>}

          <div className="row between">
            <div className="tiny muted">
              {selected.length} of {detections.length} selected
            </div>
            <button
              type="button"
              className="btn btn-primary"
              onClick={run}
              disabled={busy || detections.length === 0}
            >
              {busy ? <span className="spinner light" /> : <IconLayers />}
              {busy ? "Segmenting…" : segmentation ? "Re-run segmentation" : "Run segmentation"}
            </button>
          </div>
        </div>
      </div>

      {segmentation && (
        <div className="card">
          <div className="card-head">
            <div>
              <h2>Segmentation results</h2>
              <div className="sub">
                {segmentation.successes} success · {segmentation.failures} failed ·{" "}
                {formatNumber(segmentation.sam_time_s, 2)} s
              </div>
            </div>
            <span
              className={`badge ${
                segmentation.failures === 0 ? "badge-success" : "badge-warning"
              }`}
            >
              {segmentation.status}
            </span>
          </div>
          <div className="card-body stack">
            {segmentation.overview_url && (
              <ImageCard
                title="Combined segmentation overview"
                src={segmentation.overview_url}
                subtitle="Green masks, red skeletons, magenta detection boxes"
              />
            )}

            {segmentation.failures > 0 && (
              <div className="alert alert-warning">
                <div>
                  {segmentation.failures} detection
                  {segmentation.failures === 1 ? "" : "s"} could not be segmented. The
                  reason is shown per item below; the remaining results are still
                  valid.
                </div>
              </div>
            )}

            <div className="seg-grid">
              {segmentation.items.map((item) => (
                <div key={item.detection_id} className="seg-item">
                  <div className="row between">
                    <span className={`badge ${classBadge(item.class_id)}`}>
                      #{item.detection_id} {classLabel(item.class_id, item.class_name)}
                    </span>
                    <span
                      className={`badge ${
                        item.status === "success" ? "badge-success" : "badge-error"
                      }`}
                    >
                      {item.status}
                    </span>
                  </div>
                  {item.combined_url ? (
                    <div className="image-frame compact">
                      <img
                        src={fileUrl(item.combined_url)}
                        alt={`Segmentation ${item.detection_id}`}
                      />
                    </div>
                  ) : (
                    <div className="image-empty">{item.reason ?? "Segmentation failed"}</div>
                  )}
                  {item.status === "success" && (
                    <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
                      {item.original_mask_url && (
                        <a href={fileUrl(item.original_mask_url)} target="_blank" rel="noreferrer">
                          original mask
                        </a>
                      )}
                      {item.processed_mask_url && (
                        <a href={fileUrl(item.processed_mask_url)} target="_blank" rel="noreferrer">
                          processed mask
                        </a>
                      )}
                      {item.pruned_skeleton_url && (
                        <a href={fileUrl(item.pruned_skeleton_url)} target="_blank" rel="noreferrer">
                          pruned skeleton
                        </a>
                      )}
                      {item.main_path_url && (
                        <a href={fileUrl(item.main_path_url)} target="_blank" rel="noreferrer">
                          main path
                        </a>
                      )}
                      {item.diagnostic_overlay_url && (
                        <a href={fileUrl(item.diagnostic_overlay_url)} target="_blank" rel="noreferrer">
                          diagnostics
                        </a>
                      )}
                    </div>
                  )}
                  {[...(item.warnings ?? []), ...(item.measurement?.validation?.warnings ?? [])].length > 0 && (
                    <div className="alert alert-warning tiny">
                      {[
                        ...(item.warnings ?? []),
                        ...(item.measurement?.validation?.warnings ?? []),
                      ].map((warning, index) => (
                        <div key={`${item.detection_id}-warning-${index}`}>{warning}</div>
                      ))}
                    </div>
                  )}
                  {item.measurement && (
                    <dl className="kv">
                      {metricRows(item).map((row) => (
                        <div key={row.label} style={{ display: "contents" }}>
                          <dt>{row.label}</dt>
                          <dd>{row.value}</dd>
                        </div>
                      ))}
                    </dl>
                  )}
                </div>
              ))}
            </div>

            {successes.length > 0 && (
              <div className="row end">
                <button type="button" className="btn btn-primary" onClick={onNext}>
                  <IconArrowRight /> Continue to results
                </button>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

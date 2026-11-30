import { useEffect, useRef, useState } from "react";
import type { Analysis, Results, SegmentationItem } from "../types";
import { api, fileUrl, reportUrl } from "../services/api";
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
import { IconDownload } from "./icons";

interface Props {
  analysis: Analysis;
  onAnalysis: (analysis: Analysis) => void;
  onError: (error: unknown) => void;
  onNewAnalysis: () => void;
}

function primaryMetric(item: SegmentationItem): string {
  const measurement = item.measurement;
  if (!measurement) return "—";
  const calibrated = measurement.calibration_status === "calibrated";
  if (measurement.emphasis?.length_meaningful) {
    return calibrated
      ? formatMeters(measurement.physical_main_path_m ?? measurement.physical_length_m)
      : formatPx(measurement.main_path_length_px ?? measurement.skeleton_length_px);
  }
  return calibrated
    ? formatArea(measurement.physical_area_m2)
    : `${formatNumber(measurement.mask_area_px, 0)} px²`;
}

function widthMetric(item: SegmentationItem): string {
  const measurement = item.measurement;
  if (!measurement) return "—";
  if (measurement.emphasis?.length_meaningful) {
    return measurement.calibration_status === "calibrated"
      ? formatMillimetres(measurement.physical_mean_width_mm)
      : formatPx(measurement.mean_width_px);
  }
  return formatNumber(measurement.equivalent_diameter_px, 1) + " px eq.";
}

function areaMetric(item: SegmentationItem): string {
  const measurement = item.measurement;
  if (!measurement) return "—";
  return measurement.calibration_status === "calibrated"
    ? formatArea(measurement.physical_area_m2)
    : `${formatNumber(measurement.mask_area_px, 0)} px²`;
}

export function ResultsStep({ analysis, onAnalysis, onError, onNewAnalysis }: Props) {
  const [results, setResults] = useState<Results | null>(analysis.results);
  const [busy, setBusy] = useState(!analysis.results);
  const [localError, setLocalError] = useState<string | null>(null);
  const started = useRef(false);

  useEffect(() => {
    if (analysis.results) {
      setResults(analysis.results);
      setBusy(false);
      return;
    }
    if (started.current) return;
    started.current = true;
    setBusy(true);
    api
      .buildResults(analysis.analysis_id)
      .then(async (built) => {
        setResults(built);
        const fresh = await api.getAnalysis(analysis.analysis_id);
        onAnalysis(fresh);
      })
      .catch((error) => {
        setLocalError(error instanceof Error ? error.message : "Could not build results");
        onError(error);
      })
      .finally(() => setBusy(false));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [analysis.analysis_id]);

  if (busy && !results) {
    return (
      <div className="card">
        <div className="card-body loading-block">
          <span className="spinner" />
          <div>
            <strong>Building results…</strong>
            <div className="muted">Finalising measurements, summaries and reports.</div>
          </div>
        </div>
      </div>
    );
  }

  if (!results) {
    return (
      <div className="card">
        <div className="card-body stack">
          <div className="alert alert-error">
            {localError ?? "Results could not be generated for this analysis."}
          </div>
          <button type="button" className="btn btn-secondary" onClick={onNewAnalysis}>
            Start a new analysis
          </button>
        </div>
      </div>
    );
  }

  const summary = results.summary;
  const calibrated = summary.calibration_status === "calibrated";

  return (
    <div className="stack">
      <div className="card">
        <div className="card-head">
          <div>
            <h2>Analysis results</h2>
            <div className="sub">
              {summary.original_filename} · {summary.homography_method} homography ·{" "}
              {summary.model}
            </div>
          </div>
          <div className="row">
            <a
              className="btn btn-secondary btn-sm"
              href={reportUrl(analysis.analysis_id, "csv")}
              target="_blank"
              rel="noreferrer"
            >
              <IconDownload /> CSV
            </a>
            <a
              className="btn btn-secondary btn-sm"
              href={reportUrl(analysis.analysis_id, "json")}
              target="_blank"
              rel="noreferrer"
            >
              <IconDownload /> JSON
            </a>
          </div>
        </div>
        <div className="card-body stack">
          <div className="summary-grid">
            <div className="summary-card">
              <span>YOLO detections</span>
              <strong>{summary.detection_count}</strong>
              <span className="tiny muted">
                {summary.segmentation_successes} segmented · {summary.segmentation_failures}{" "}
                failed
              </span>
            </div>
            <div className="summary-card">
              <span>Calibration</span>
              <strong>
                {summary.calibration_status === "calibrated"
                  ? "Metric"
                  : summary.calibration_status === "partial"
                    ? "Partial"
                    : "Pixels only"}
              </strong>
              <span className="tiny muted">
                {calibrated
                  ? `${formatNumber(summary.scale_x_m_per_px, 4)} / ${formatNumber(
                      summary.scale_y_m_per_px,
                      4,
                    )} m/px`
                  : "No physical dimensions supplied"}
              </span>
            </div>
            <div className="summary-card">
              <span>Bird's-eye view</span>
              <strong>
                {summary.bev_width ?? "—"} × {summary.bev_height ?? "—"}
              </strong>
              <span className="tiny muted">
                {summary.automatic_confidence != null
                  ? `Auto confidence ${summary.automatic_confidence.toFixed(2)}`
                  : "Manual four-point selection"}
              </span>
            </div>
            <div className="summary-card">
              <span>Processing time</span>
              <strong>{formatNumber(summary.total_processing_s, 1)} s</strong>
              <span className="tiny muted">End-to-end analysis</span>
            </div>
          </div>

          <div className="section-title">Visual pipeline</div>
          <div className="visual-grid">
            <ImageCard title="Original photo" src={results.visualizations.original_url} />
            <ImageCard
              title="Homography preview"
              src={results.visualizations.homography_preview_url}
            />
            <ImageCard title="Bird's-eye view" src={results.visualizations.bev_url} />
            <ImageCard title="YOLO detections" src={results.visualizations.yolo_url} />
          </div>
          {results.visualizations.sam_overview_url && (
            <ImageCard
              title="MobileSAM segmentation overview"
              src={results.visualizations.sam_overview_url}
              subtitle="Green masks, red skeletons, magenta detection boxes"
            />
          )}
        </div>
      </div>

      <div className="card">
        <div className="card-head">
          <div>
            <h2>Measurements</h2>
            <div className="sub">
              {results.rows.length} detection{results.rows.length === 1 ? "" : "s"} ·{" "}
              {summary.measurement_summary?.needs_review ?? 0} need review
            </div>
          </div>
        </div>
        <div className="card-body stack">
          {results.rows.length === 0 ? (
            <div className="alert alert-warning">No measurements are available.</div>
          ) : (
            <div className="table-wrap">
              <table className="table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Class</th>
                    <th>Status</th>
                    <th>Primary</th>
                    <th>Width / diameter</th>
                    <th>Area</th>
                    <th>Perimeter</th>
                    <th>Artifacts</th>
                  </tr>
                </thead>
                <tbody>
                  {results.rows.map((item) => (
                    <tr key={item.detection_id}>
                      <td>#{item.detection_id}</td>
                      <td>
                        <span className={`badge ${classBadge(item.class_id)}`}>
                          {classLabel(item.class_id, item.class_name)}
                        </span>
                      </td>
                      <td>
                        <span
                          className={`badge ${
                            item.status === "success" ? "badge-success" : "badge-error"
                          }`}
                        >
                          {item.status}
                        </span>
                      </td>
                      <td>{primaryMetric(item)}</td>
                      <td>{widthMetric(item)}</td>
                      <td>{areaMetric(item)}</td>
                      <td>
                        {item.measurement
                          ? formatPx(item.measurement.contour_perimeter_px)
                          : "—"}
                      </td>
                      <td>
                        <div className="row" style={{ gap: 8 }}>
                          {item.combined_url && (
                            <a href={fileUrl(item.combined_url)} target="_blank" rel="noreferrer">
                              combined
                            </a>
                          )}
                          {item.mask_url && (
                            <a href={fileUrl(item.mask_url)} target="_blank" rel="noreferrer">
                              original mask
                            </a>
                          )}
                          {item.processed_mask_url && (
                            <a href={fileUrl(item.processed_mask_url)} target="_blank" rel="noreferrer">
                              processed mask
                            </a>
                          )}
                          {item.skeleton_url && (
                            <a href={fileUrl(item.skeleton_url)} target="_blank" rel="noreferrer">
                              skeleton
                            </a>
                          )}
                          {item.pruned_skeleton_url && (
                            <a href={fileUrl(item.pruned_skeleton_url)} target="_blank" rel="noreferrer">
                              pruned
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
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          <div className="row end">
            <button type="button" className="btn btn-secondary" onClick={onNewAnalysis}>
              Start a new analysis
            </button>
          </div>
        </div>
      </div>

      {results.rows.some((item) => item.combined_url) && (
        <div className="card">
          <div className="card-head">
            <div>
              <h2>Per-detection detail</h2>
              <div className="sub">Masks, skeletons and class-specific measurements</div>
            </div>
          </div>
          <div className="card-body">
            <div className="seg-grid">
              {results.rows.map((item) => (
                <div key={item.detection_id} className="seg-item">
                  <div className="row between">
                    <span className={`badge ${classBadge(item.class_id)}`}>
                      #{item.detection_id} {classLabel(item.class_id, item.class_name)}
                    </span>
                    <span className="tiny muted">
                      conf {formatNumber(item.confidence, 2)} ·{" "}
                      {formatPercent(item.measurement?.coverage_ratio_in_yolo_box ?? null)}
                    </span>
                  </div>
                  {item.combined_url ? (
                    <div className="image-frame compact">
                      <img
                        src={fileUrl(item.combined_url)}
                        alt={`Detection ${item.detection_id}`}
                      />
                    </div>
                  ) : (
                    <div className="image-empty">{item.reason ?? "No segmentation"}</div>
                  )}
                  {item.measurement ? (
                    <dl className="kv">
                      <dt>Primary</dt>
                      <dd>{primaryMetric(item)}</dd>
                      <dt>Width / diameter</dt>
                      <dd>{widthMetric(item)}</dd>
                      <dt>Area</dt>
                      <dd>{areaMetric(item)}</dd>
                      <dt>Perimeter</dt>
                      <dd>{formatPx(item.measurement.contour_perimeter_px)}</dd>
                       <dt>Components</dt>
                       <dd>{item.measurement.connected_components ?? "—"}</dd>
                       <dt>Branches / junctions</dt>
                       <dd>
                         {item.measurement.branch_count ?? "—"} /{" "}
                         {item.measurement.junction_pixels ?? "—"}
                       </dd>
                       <dt>Main / network length</dt>
                       <dd>
                         {formatPx(
                           item.measurement.main_path_length_px ??
                             item.measurement.skeleton_length_px,
                         )}{" "}
                         / {formatPx(item.measurement.network_length_px)}
                       </dd>
                       {item.measurement.validation?.warnings && (
                         <>
                           <dt>Review</dt>
                           <dd>
                             {item.measurement.validation.warnings.join(" ")}
                           </dd>
                         </>
                       )}
                     </dl>

                  ) : (
                    <div className="tiny muted">{item.reason ?? "Measurement unavailable"}</div>
                  )}
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

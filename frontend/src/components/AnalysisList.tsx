import { useEffect, useState } from "react";
import type { AnalysisSummary } from "../types";
import { api, fileUrl } from "../services/api";
import { formatDate } from "../lib/format";
import { IconHistory, IconPlus, IconTrash } from "./icons";

interface Props {
  onOpen: (analysisId: string) => void;
  onNew: () => void;
  onError: (error: unknown) => void;
  refreshToken?: number;
}

function statusBadge(status: string): string {
  switch (status) {
    case "completed":
      return "badge-success";
    case "detected":
    case "segmented":
      return "badge-blue";
    case "uploaded":
      return "badge-neutral";
    default:
      return "badge-warning";
  }
}

export function AnalysisList({ onOpen, onNew, onError, refreshToken }: Props) {
  const [analyses, setAnalyses] = useState<AnalysisSummary[] | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    api
      .listAnalyses()
      .then((response) => {
        if (active) setAnalyses(response.analyses);
      })
      .catch((error) => {
        onError(error);
        if (active) setAnalyses([]);
      });
    return () => {
      active = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [refreshToken]);

  const remove = async (item: AnalysisSummary) => {
    const confirmed = window.confirm(
      `Delete the analysis of "${item.original_filename}"? This removes its stored images and reports.`,
    );
    if (!confirmed) return;
    setBusyId(item.analysis_id);
    try {
      await api.deleteAnalysis(item.analysis_id);
      setAnalyses((current) =>
        current ? current.filter((entry) => entry.analysis_id !== item.analysis_id) : current,
      );
    } catch (error) {
      onError(error);
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="card">
      <div className="card-body">
        {analyses === null ? (
          <div className="loading-block">
            <span className="spinner" /> Loading analyses…
          </div>
        ) : analyses.length === 0 ? (
          <div className="empty-state">
            <IconHistory width={28} height={28} />
            <h3>No analyses yet</h3>
            <p>Upload a road image to run the full detection and measurement pipeline.</p>
            <button type="button" className="btn btn-primary" onClick={onNew}>
              <IconPlus /> Start the first analysis
            </button>
          </div>
        ) : (
          <div className="analysis-grid">
            {analyses.map((item) => (
              <div key={item.analysis_id} className="analysis-card">
                <button
                  type="button"
                  className="analysis-thumb"
                  onClick={() => onOpen(item.analysis_id)}
                  title="Open analysis"
                >
                  <img
                    src={fileUrl(item.bev_url ?? item.original_url)}
                    alt={item.original_filename}
                    loading="lazy"
                  />
                </button>
                <div className="analysis-body">
                  <div className="row between">
                    <strong className="truncate" title={item.original_filename}>
                      {item.original_filename}
                    </strong>
                    <span className={`badge ${statusBadge(item.status)}`}>{item.status}</span>
                  </div>
                  <div className="tiny muted">{formatDate(item.created_at)}</div>
                  <dl className="kv compact">
                    <dt>Homography</dt>
                    <dd>{item.homography_method ?? "—"}</dd>
                    <dt>Model</dt>
                    <dd className="truncate">{item.model ?? "—"}</dd>
                    <dt>Detections</dt>
                    <dd>{item.detection_count ?? "—"}</dd>
                    <dt>Segmented</dt>
                    <dd>{item.segmentation_successes ?? "—"}</dd>
                    <dt>Calibration</dt>
                    <dd>{item.calibration_status ?? "—"}</dd>
                  </dl>
                  <div className="row between">
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => onOpen(item.analysis_id)}
                    >
                      Open
                    </button>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={() => remove(item)}
                      disabled={busyId === item.analysis_id}
                    >
                      <IconTrash /> Delete
                    </button>
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

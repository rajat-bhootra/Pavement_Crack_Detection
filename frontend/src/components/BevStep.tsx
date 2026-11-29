import type { Analysis } from "../types";
import { formatNumber } from "../lib/format";
import { ImageCard } from "./ImageCard";
import { IconArrowRight, IconArrowLeft, IconInfo } from "./icons";

const CORNER_LABELS = ["P1 (top-left)", "P2 (top-right)", "P3 (bottom-right)", "P4 (bottom-left)"];

interface Props {
  analysis: Analysis;
  onNext: () => void;
  onBack: () => void;
}

export function BevStep({ analysis, onNext, onBack }: Props) {
  const homography = analysis.homography;
  if (!homography?.bev_url) {
    return (
      <div className="card">
        <div className="card-body stack">
          <div className="alert alert-error">
            No bird's-eye view exists yet. Generate one in the homography step.
          </div>
          <button type="button" className="btn btn-secondary" onClick={onBack}>
            <IconArrowLeft /> Back to homography
          </button>
        </div>
      </div>
    );
  }

  const calibrated = homography.calibration_status === "calibrated";

  return (
    <div className="stack">
      <div className="card">
        <div className="card-head">
          <div>
            <h2>Review the bird's-eye view</h2>
          </div>
          <span className="badge badge-neutral">
            {homography.bev_width} × {homography.bev_height} px
          </span>
        </div>
        <div className="card-body stack">
          <ImageCard
            title="Bird's-eye view"
            src={homography.bev_url}
            subtitle={`${homography.method} homography · ${homography.status}`}
          />
          {homography.method === "automatic" && homography.corners && (
            <div>
              <div className="section-title">Corners used for this BEV</div>
              <dl className="kv">
                {CORNER_LABELS.map((label, index) => (
                  <div key={label} style={{ display: "contents" }}>
                    <dt>{label}</dt>
                    <dd>
                      ({homography.corners![index][0].toFixed(1)},{" "}
                      {homography.corners![index][1].toFixed(1)})
                    </dd>
                  </div>
                ))}
              </dl>
            </div>
          )}
          <div className="split">
            <div>
              <div className="section-title">Calibration</div>
              <dl className="kv">
                <dt>Status</dt>
                <dd>
                  <span
                    className={`badge ${
                      calibrated
                        ? "badge-success"
                        : homography.calibration_status === "partial"
                          ? "badge-warning"
                          : "badge-neutral"
                    }`}
                  >
                    {homography.calibration_status}
                  </span>
                </dd>
                <dt>Real-world width</dt>
                <dd>
                  {homography.physical_width_m != null
                    ? `${homography.physical_width_m} m`
                    : "—"}
                </dd>
                <dt>Real-world length</dt>
                <dd>
                  {homography.physical_length_m != null
                    ? `${homography.physical_length_m} m`
                    : "—"}
                </dd>
                <dt>Scale X</dt>
                <dd>
                  {homography.scale_x_m_per_px != null
                    ? `${formatNumber(homography.scale_x_m_per_px, 5)} m/px`
                    : "—"}
                </dd>
                <dt>Scale Y</dt>
                <dd>
                  {homography.scale_y_m_per_px != null
                    ? `${formatNumber(homography.scale_y_m_per_px, 5)} m/px`
                    : "—"}
                </dd>
                <dt>Method</dt>
                <dd>{homography.method}</dd>
                {homography.confidence != null && (
                  <>
                    <dt>Auto confidence</dt>
                    <dd>{formatNumber(homography.confidence, 3)}</dd>
                  </>
                )}
              </dl>
            </div>
            <div className="stack">
              {homography.notes.length > 0 && (
                <div>
                  <div className="section-title">Notes</div>
                  <ul className="notes">
                    {homography.notes.map((note) => (
                      <li key={note}>{note}</li>
                    ))}
                  </ul>
                </div>
              )}
              <div className="alert alert-info">
                <div>
                  <IconInfo width={13} height={13} /> If the perspective is wrong, go
                  back and adjust the four corners or the physical dimensions.
                </div>
              </div>
            </div>
          </div>
          <div className="row between">
            <button type="button" className="btn btn-secondary" onClick={onBack}>
              <IconArrowLeft /> Adjust homography
            </button>
            <button type="button" className="btn btn-primary" onClick={onNext}>
              <IconArrowRight /> Continue to detection
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

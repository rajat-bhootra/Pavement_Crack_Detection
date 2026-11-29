import { useCallback, useEffect, useMemo, useState } from "react";
import type { Analysis, Health, Settings } from "./types";
import { api, ApiError, fileUrl } from "./services/api";
import { Sidebar, type View } from "./components/Sidebar";
import { Stepper } from "./components/Stepper";
import { UploadStep } from "./components/UploadStep";
import { HomographyStep } from "./components/HomographyStep";
import { BevStep } from "./components/BevStep";
import { DetectionStep } from "./components/DetectionStep";
import { SegmentationStep } from "./components/SegmentationStep";
import { ResultsStep } from "./components/ResultsStep";
import { AnalysisList } from "./components/AnalysisList";
import { ModelInfoView } from "./components/ModelInfo";
import { SettingsPanel } from "./components/SettingsPanel";
import { IconAlert, IconArrowRight, IconCheck, IconPlus, IconX } from "./components/icons";

const STEPS = [
  "Upload",
  "Homography",
  "Bird's-eye view",
  "Detection",
  "Segmentation",
  "Results",
];

const VIEW_TITLES: Record<View, string> = {
  new: "New analysis",
  analyses: "Previous analyses",
  models: "Model information",
  settings: "Settings",
};

interface Toast {
  type: "success" | "error" | "info";
  message: string;
}

function errorMessage(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  if (error instanceof Error) return error.message;
  return String(error);
}

function stepFor(analysis: Analysis): number {
  if (analysis.results) return 5;
  if (analysis.segmentation) return 4;
  if (analysis.detection) return 3;
  if (analysis.homography?.bev_url) return 2;
  return 1;
}

export default function App() {
  const [view, setView] = useState<View>("new");
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [step, setStep] = useState(0);
  const [health, setHealth] = useState<Health | null>(null);
  const [healthLoaded, setHealthLoaded] = useState(false);
  const [toast, setToast] = useState<Toast | null>(null);
  const [loadingAnalysis, setLoadingAnalysis] = useState(false);
  const [listToken, setListToken] = useState(0);

  const showError = useCallback((error: unknown) => {
    setToast({ type: "error", message: errorMessage(error) });
  }, []);

  const loadHealth = useCallback(async () => {
    try {
      const next = await api.health();
      setHealth(next);
    } catch {
      setHealth(null);
    } finally {
      setHealthLoaded(true);
    }
  }, []);

  useEffect(() => {
    void loadHealth();
    const timer = window.setInterval(() => void loadHealth(), 20000);
    return () => window.clearInterval(timer);
  }, [loadHealth]);

  useEffect(() => {
    if (!toast) return;
    const timer = window.setTimeout(
      () => setToast(null),
      toast.type === "error" ? 8000 : 4500,
    );
    return () => window.clearTimeout(timer);
  }, [toast]);

  const enabledUpTo = useMemo(() => {
    if (!analysis) return 0;
    let value = 1;
    if (analysis.homography?.bev_url) value = 3;
    if (analysis.detection && analysis.detection.count > 0) value = 4;
    if (analysis.segmentation && analysis.segmentation.successes > 0) value = 5;
    return value;
  }, [analysis]);

  const completed = useMemo(() => {
    const done: number[] = [];
    if (analysis) done.push(0);
    if (analysis?.homography) done.push(1);
    if (analysis?.homography?.bev_url) done.push(2);
    if (analysis?.detection) done.push(3);
    if (analysis?.segmentation) done.push(4);
    if (analysis?.results) done.push(5);
    return done;
  }, [analysis]);

  useEffect(() => {
    if (step > enabledUpTo) setStep(enabledUpTo);
  }, [enabledUpTo, step]);

  const onUploaded = (uploaded: Analysis) => {
    setAnalysis(uploaded);
    setStep(1);
    setView("new");
    setToast({ type: "success", message: "Image uploaded. Choose a homography method." });
    setListToken((value) => value + 1);
  };

  const openAnalysis = async (analysisId: string) => {
    setLoadingAnalysis(true);
    try {
      const loaded = await api.getAnalysis(analysisId);
      setAnalysis(loaded);
      setStep(stepFor(loaded));
      setView("new");
    } catch (error) {
      showError(error);
    } finally {
      setLoadingAnalysis(false);
    }
  };

  const startNew = () => {
    setAnalysis(null);
    setStep(0);
    setView("new");
  };

  const onSettingsSaved = (_settings: Settings) => {
    setToast({ type: "success", message: "Settings saved." });
    void loadHealth();
  };

  const guard = (message: string, target: number, label: string) => (
    <div className="card">
      <div className="card-body stack">
        <div className="alert alert-warning">
          <div>
            <strong>This step is not available yet.</strong>
            <div>{message}</div>
          </div>
        </div>
        <div className="row">
          <button type="button" className="btn btn-primary" onClick={() => setStep(target)}>
            <IconArrowRight /> {label}
          </button>
        </div>
      </div>
    </div>
  );

  const renderStep = () => {
    if (!analysis) {
      return <UploadStep onUploaded={onUploaded} onError={showError} />;
    }
    switch (step) {
      case 0:
        return <UploadStep onUploaded={onUploaded} onError={showError} />;
      case 1:
        return (
          <HomographyStep
            analysis={analysis}
            onAnalysis={setAnalysis}
            onNext={() => setStep(2)}
            onError={showError}
          />
        );
      case 2:
        return analysis.homography?.bev_url ? (
          <BevStep analysis={analysis} onNext={() => setStep(3)} onBack={() => setStep(1)} />
        ) : (
          guard("Generate a bird's-eye view first.", 1, "Go to homography")
        );
      case 3:
        return analysis.homography?.bev_url ? (
          <DetectionStep
            analysis={analysis}
            health={health}
            onAnalysis={setAnalysis}
            onNext={() => setStep(4)}
            onError={showError}
          />
        ) : (
          guard("Generate a bird's-eye view first.", 1, "Go to homography")
        );
      case 4:
        return analysis.detection ? (
          <SegmentationStep
            analysis={analysis}
            onAnalysis={setAnalysis}
            onNext={() => setStep(5)}
            onError={showError}
          />
        ) : (
          guard("Run YOLO detection first.", 3, "Go to detection")
        );
      case 5:
        return analysis.segmentation ? (
          <ResultsStep
            analysis={analysis}
            onAnalysis={setAnalysis}
            onError={showError}
            onNewAnalysis={startNew}
          />
        ) : (
          guard("Run segmentation first.", 4, "Go to segmentation")
        );
      default:
        return null;
    }
  };

  return (
    <div className="app-shell">
      <Sidebar view={view} onChange={setView} health={health} />
      <main className="main">
        <div className="topbar">
          <div>
            <div className="topbar-title">{VIEW_TITLES[view]}</div>
            <div className="topbar-sub">
              Pavement crack detection, segmentation and calibrated measurement
            </div>
          </div>
          <div className="row">
            {view !== "new" && (
              <button type="button" className="btn btn-primary btn-sm" onClick={startNew}>
                <IconPlus /> New analysis
              </button>
            )}
          </div>
        </div>

        <div className="content">
          {view === "new" && (
            <>
              {healthLoaded && !health && (
                <div className="alert alert-error" style={{ marginBottom: 16 }}>
                  <div>
                    <strong>Backend unreachable.</strong> Start it with{" "}
                    <span className="mono">
                      .venv-sam/bin/uvicorn backend.app.main:app --port 8000
                    </span>
                    .
                  </div>
                </div>
              )}

              {loadingAnalysis && (
                <div className="card" style={{ marginBottom: 16 }}>
                  <div className="card-body loading-block">
                    <span className="spinner" /> Loading analysis…
                  </div>
                </div>
              )}

              {analysis && (
                <div className="analysis-banner">
                  <div className="analysis-banner-main">
                    <div className="analysis-thumb-sm">
                      <img
                        src={fileUrl(analysis.original_url)}
                        alt={analysis.original_filename}
                      />
                    </div>
                    <div>
                      <strong className="truncate">{analysis.original_filename}</strong>
                      <div className="tiny muted">
                        {analysis.image_width} × {analysis.image_height} px ·{" "}
                        {analysis.homography
                          ? `${analysis.homography.method} homography`
                          : "awaiting homography"}
                        {analysis.homography
                          ? ` · ${analysis.homography.calibration_status.replace("_", " ")}`
                          : ""}
                      </div>
                    </div>
                  </div>
                  <div className="row">
                    {analysis.homography?.bev_url && (
                      <span className="badge badge-blue">
                        BEV {analysis.homography.bev_width}×{analysis.homography.bev_height}
                      </span>
                    )}
                    {analysis.detection && (
                      <span
                        className={`badge ${
                          analysis.detection.count > 0 ? "badge-success" : "badge-warning"
                        }`}
                      >
                        {analysis.detection.count} detection
                        {analysis.detection.count === 1 ? "" : "s"}
                      </span>
                    )}
                    {analysis.segmentation && (
                      <span className="badge badge-purple">
                        {analysis.segmentation.successes} segmented
                      </span>
                    )}
                    <button type="button" className="btn btn-ghost btn-sm" onClick={startNew}>
                      Start over
                    </button>
                  </div>
                </div>
              )}

              <div className="card" style={{ marginBottom: 18 }}>
                <div className="card-body" style={{ padding: "14px 18px" }}>
                  <Stepper
                    steps={STEPS}
                    current={step}
                    completed={completed}
                    enabledUpTo={enabledUpTo}
                    onSelect={setStep}
                  />
                </div>
              </div>

              {renderStep()}
            </>
          )}

          {view === "analyses" && (
            <AnalysisList
              onOpen={openAnalysis}
              onNew={startNew}
              onError={showError}
              refreshToken={listToken}
            />
          )}

          {view === "models" && <ModelInfoView health={health} onError={showError} />}

          {view === "settings" && (
            <SettingsPanel onSaved={onSettingsSaved} onError={showError} />
          )}
        </div>
      </main>

      {toast && (
        <div className={`toast ${toast.type}`} role="status">
          <span className="toast-icon">
            {toast.type === "success" ? (
              <IconCheck width={14} height={14} />
            ) : toast.type === "error" ? (
              <IconAlert width={14} height={14} />
            ) : (
              <IconAlert width={14} height={14} />
            )}
          </span>
          <span>{toast.message}</span>
          <button type="button" className="toast-close" onClick={() => setToast(null)}>
            <IconX width={13} height={13} />
          </button>
        </div>
      )}
    </div>
  );
}

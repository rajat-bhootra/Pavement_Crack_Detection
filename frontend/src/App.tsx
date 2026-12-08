import { useCallback, useEffect, useMemo, useState } from "react";
import type { Analysis, Health, Settings } from "./types";
import { api, ApiError, fileUrl } from "./services/api";
import { cn } from "./lib/utils";
import { Sidebar, type View } from "./components/Sidebar";
import { Stepper } from "./components/Stepper";
import { UploadStep } from "./components/UploadStep";
import { HomographyStep } from "./components/HomographyStep";
import { BevStep } from "./components/BevStep";
import { DetectionStep } from "./components/DetectionStep";
import { SegmentationStep } from "./components/SegmentationStep";
import { ResultsStep } from "./components/ResultsStep";
import { AnalysisList } from "./components/AnalysisList";
import { SettingsPanel } from "./components/SettingsPanel";
import { Alert, AlertDescription, AlertTitle } from "./components/ui/alert";
import { Badge } from "./components/ui/badge";
import { Button } from "./components/ui/button";
import { Card, CardContent } from "./components/ui/card";
import { Spinner } from "./components/ui/spinner";
import {
  IconAlert,
  IconArrowRight,
  IconCheck,
  IconInfo,
  IconMoon,
  IconPlus,
  IconSun,
  IconX,
} from "./components/icons";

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
  settings: "Settings",
};

type Theme = "dark" | "light";
const THEME_KEY = "pavement-theme";

function initialTheme(): Theme {
  return document.documentElement.dataset.theme === "light" ? "light" : "dark";
}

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
  const [theme, setTheme] = useState<Theme>(initialTheme);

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

  useEffect(() => {
    const root = document.documentElement;
    root.dataset.theme = theme;
    root.classList.toggle("dark", theme === "dark");
    try {
      window.localStorage.setItem(THEME_KEY, theme);
    } catch {}
  }, [theme]);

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
    <Card>
      <CardContent className="space-y-4 p-5">
        <Alert variant="warning">
          <IconAlert />
          <AlertTitle>This step is not available yet.</AlertTitle>
          <AlertDescription>{message}</AlertDescription>
        </Alert>
        <Button onClick={() => setStep(target)}>
          <IconArrowRight /> {label}
        </Button>
      </CardContent>
    </Card>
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
    <div className="min-h-screen bg-background text-foreground">
      <Sidebar view={view} onChange={setView} />

      <main className="min-w-0 lg:pl-64">
        <header className="sticky top-0 z-30 border-b bg-background/85 backdrop-blur">
          <div className="mx-auto flex max-w-7xl items-center justify-between gap-3 px-4 py-3 sm:px-6">
            <div className="min-w-0 flex-1">
              <h1 className="truncate text-sm font-semibold">{VIEW_TITLES[view]}</h1>
              <p className="truncate text-xs text-muted-foreground">
                Pavement crack detection, segmentation and calibrated measurement
              </p>
            </div>
            <div className="flex shrink-0 items-center gap-2">
              <Button
                type="button"
                variant="ghost"
                size="icon"
                onClick={() => setTheme((value) => (value === "dark" ? "light" : "dark"))}
                aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
                title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
              >
                {theme === "dark" ? <IconSun /> : <IconMoon />}
              </Button>
              {view !== "new" && (
                <Button type="button" size="sm" onClick={startNew}>
                  <IconPlus /> New analysis
                </Button>
              )}
            </div>
          </div>
        </header>

        <div className="mx-auto max-w-7xl space-y-4 px-4 py-5 sm:px-6 sm:py-6">
          {view === "new" && (
            <>
              {healthLoaded && !health && (
                <Alert variant="destructive">
                  <IconAlert />
                  <AlertTitle>Backend unreachable.</AlertTitle>
                  <AlertDescription>
                    Start it with{" "}
                    <code className="rounded bg-black/10 px-1 py-0.5 font-mono text-[11px] dark:bg-white/10">
                      .venv-sam/bin/uvicorn backend.app.main:app --port 8000
                    </code>
                    .
                  </AlertDescription>
                </Alert>
              )}

              {loadingAnalysis && (
                <Card>
                  <CardContent className="flex items-center gap-2 p-4 text-sm text-muted-foreground">
                    <Spinner /> Loading analysis…
                  </CardContent>
                </Card>
              )}

              {analysis && (
                <Card>
                  <CardContent className="flex flex-col gap-3 p-4 sm:flex-row sm:items-center sm:justify-between">
                    <div className="flex min-w-0 items-center gap-3">
                      <div className="h-14 w-20 shrink-0 overflow-hidden rounded-md border bg-muted">
                        <img
                          src={fileUrl(analysis.original_url)}
                          alt={analysis.original_filename}
                          className="h-full w-full object-cover"
                        />
                      </div>
                      <div className="min-w-0">
                        <div className="truncate text-sm font-semibold">
                          {analysis.original_filename}
                        </div>
                        <div className="text-xs text-muted-foreground">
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
                    <div className="flex flex-wrap items-center gap-1.5">
                      {analysis.homography?.bev_url && (
                        <Badge variant="info">
                          BEV {analysis.homography.bev_width}×{analysis.homography.bev_height}
                        </Badge>
                      )}
                      {analysis.detection && (
                        <Badge
                          variant={analysis.detection.count > 0 ? "success" : "warning"}
                        >
                          {analysis.detection.count} detection
                          {analysis.detection.count === 1 ? "" : "s"}
                        </Badge>
                      )}
                      {analysis.segmentation && (
                        <Badge variant="purple">
                          {analysis.segmentation.successes} segmented
                        </Badge>
                      )}
                      <Button type="button" variant="ghost" size="sm" onClick={startNew}>
                        Start over
                      </Button>
                    </div>
                  </CardContent>
                </Card>
              )}

              <Card>
                <CardContent className="p-2 sm:p-3">
                  <Stepper
                    steps={STEPS}
                    current={step}
                    completed={completed}
                    enabledUpTo={enabledUpTo}
                    onSelect={setStep}
                  />
                </CardContent>
              </Card>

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

          {view === "settings" && (
            <SettingsPanel onSaved={onSettingsSaved} onError={showError} />
          )}
        </div>
      </main>

      {toast && (
        <div
          className={cn(
            "fixed bottom-4 right-4 z-[100] flex w-[calc(100%-2rem)] max-w-sm items-start gap-2.5 rounded-lg border bg-card p-3 text-sm shadow-lg animate-fade-in",
            toast.type === "error" && "border-destructive/40",
            toast.type === "success" && "border-emerald-500/30",
          )}
          role="status"
        >
          <span
            className={cn(
              "mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-full",
              toast.type === "success"
                ? "bg-emerald-500/10 text-emerald-600 dark:text-emerald-300"
                : toast.type === "error"
                  ? "bg-destructive/10 text-destructive"
                  : "bg-sky-500/10 text-sky-600 dark:text-sky-300",
            )}
          >
            {toast.type === "success" ? (
              <IconCheck width={14} height={14} />
            ) : toast.type === "error" ? (
              <IconAlert width={14} height={14} />
            ) : (
              <IconInfo width={14} height={14} />
            )}
          </span>
          <span className="flex-1 leading-relaxed">{toast.message}</span>
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            onClick={() => setToast(null)}
            aria-label="Dismiss notification"
          >
            <IconX width={13} height={13} />
          </Button>
        </div>
      )}
    </div>
  );
}

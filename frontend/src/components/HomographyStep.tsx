import { useMemo, useState, type ReactNode } from "react";
import type { Analysis, AutomaticResult, Point } from "../types";
import { api, ApiError, fileUrl } from "../services/api";
import { cn } from "../lib/utils";
import { ImageCard } from "./ImageCard";
import { ManualPointSelector } from "./ManualPointSelector";
import { Alert, AlertDescription, AlertTitle } from "./ui/alert";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "./ui/card";
import { Input } from "./ui/input";
import { Label } from "./ui/label";
import { Spinner } from "./ui/spinner";
import { IconArrowRight, IconPlay, IconTarget } from "./icons";

interface Props {
  analysis: Analysis;
  onAnalysis: (analysis: Analysis) => void;
  onNext: () => void;
  onError: (error: unknown) => void;
}

type Method = "manual" | "automatic";

const CORNER_LABELS = ["P1 (top-left)", "P2 (top-right)", "P3 (bottom-right)", "P4 (bottom-left)"];

interface FieldProps {
  label: string;
  htmlFor?: string;
  hint?: string;
  children: ReactNode;
}

function Field({ label, htmlFor, hint, children }: FieldProps) {
  return (
    <div className="space-y-1.5">
      <Label htmlFor={htmlFor}>{label}</Label>
      {children}
      {hint && <p className="text-[11px] leading-relaxed text-muted-foreground">{hint}</p>}
    </div>
  );
}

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
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle>Choose a homography method</CardTitle>
        </CardHeader>
        <CardContent className="space-y-5">
          <div className="grid gap-3 md:grid-cols-2">
            <button
              type="button"
              className={cn(
                "rounded-lg border p-4 text-left transition-colors",
                method === "manual"
                  ? "border-primary bg-primary/5 ring-2 ring-primary/15"
                  : "hover:border-primary/40 hover:bg-muted/30",
              )}
              onClick={() => setMethod("manual")}
            >
              <h3 className="flex items-center gap-2 text-sm font-semibold">
                <IconTarget width={15} height={15} /> Manual four-point selection
              </h3>
              <p className="mt-2 text-xs leading-relaxed text-muted-foreground">
                Click the four road corners in order. Supports zoom, pan and
                repositioning. Works on any resolution.
              </p>
            </button>
            <button
              type="button"
              className={cn(
                "rounded-lg border p-4 text-left transition-colors",
                method === "automatic"
                  ? "border-primary bg-primary/5 ring-2 ring-primary/15"
                  : "hover:border-primary/40 hover:bg-muted/30",
              )}
              onClick={() => setMethod("automatic")}
            >
              <h3 className="flex items-center gap-2 text-sm font-semibold">
                <IconPlay width={15} height={15} /> Automatic lane detection
              </h3>
              <p className="mt-2 text-xs leading-relaxed text-muted-foreground">
                Finds the lane boundaries from white paint, snaps to the inner
                edges, and warps only the driving lane.
              </p>
            </button>
          </div>

          <div className="space-y-3">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
              Physical calibration (optional)
            </div>
            <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
              <Field
                label="Real-world width (m)"
                htmlFor="phys-width"
                hint="Across the selected road region"
              >
                <Input
                  id="phys-width"
                  type="number"
                  min="0"
                  step="0.01"
                  placeholder="e.g. 3.5"
                  value={width}
                  onChange={(event) => setWidth(event.target.value)}
                />
              </Field>
              <Field
                label="Real-world length (m)"
                htmlFor="phys-length"
                hint="Along the selected road region"
              >
                <Input
                  id="phys-length"
                  type="number"
                  min="0"
                  step="0.01"
                  placeholder="e.g. 10"
                  value={length}
                  onChange={(event) => setLength(event.target.value)}
                />
              </Field>
              <Field label="Output resolution (px)">
                <div className="flex items-center gap-2">
                  <Input
                    type="number"
                    min="64"
                    max="3000"
                    value={outputWidth}
                    onChange={(event) => setOutputWidth(event.target.value)}
                    aria-label="Output width"
                  />
                  <span className="text-xs text-muted-foreground">×</span>
                  <Input
                    type="number"
                    min="64"
                    max="3000"
                    value={outputHeight}
                    onChange={(event) => setOutputHeight(event.target.value)}
                    aria-label="Output height"
                  />
                </div>
              </Field>
            </div>
          </div>

          {localError && (
            <Alert variant="destructive">
              <AlertDescription>{localError}</AlertDescription>
            </Alert>
          )}
        </CardContent>
      </Card>

      {method === "manual" && (
        <Card>
          <CardHeader>
            <div className="space-y-1">
              <CardTitle>Select four road corners</CardTitle>
              <CardDescription>
                Click P1 (top-left), P2 (top-right), P3 (bottom-right), P4
                (bottom-left). Drag points to fine-tune.
              </CardDescription>
            </div>
            <Badge variant="outline">
              {analysis.image_width} × {analysis.image_height} px
            </Badge>
          </CardHeader>
          <CardContent className="space-y-4">
            <ManualPointSelector
              imageUrl={fileUrl(analysis.original_url)}
              points={points}
              onChange={setPoints}
              onReset={() => setPoints([])}
            />
            <div className="flex justify-end">
              <Button
                type="button"
                onClick={generateManual}
                disabled={busy || points.length !== 4}
              >
                {busy ? <Spinner /> : <IconArrowRight />}
                {busy ? "Generating BEV…" : "Generate bird's-eye view"}
              </Button>
            </div>
          </CardContent>
        </Card>
      )}

      {method === "automatic" && (
        <Card>
          <CardHeader>
            <div className="space-y-1">
              <CardTitle>Automatic lane detection</CardTitle>
              <CardDescription>
                The result is reviewed before it is used. Low confidence never
                silently produces a BEV.
              </CardDescription>
            </div>
            <Button
              type="button"
              onClick={() => runAutomatic(false)}
              disabled={autoBusy}
              className="w-full sm:w-auto"
            >
              {autoBusy ? <Spinner /> : <IconPlay />}
              {autoBusy ? "Detecting…" : "Detect automatically"}
            </Button>
          </CardHeader>
          <CardContent className="space-y-5">
            <div className="space-y-3">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                Detection tuning
              </div>
              <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
                <Field
                  label="Horizon / ROI top"
                  htmlFor="roi-top"
                  hint="Fraction of image height ignored above the road."
                >
                  <Input
                    id="roi-top"
                    type="number"
                    min="0.05"
                    max="0.60"
                    step="0.01"
                    value={roiTop}
                    onChange={(event) => setRoiTop(event.target.value)}
                  />
                </Field>
                <Field
                  label="Paint contrast"
                  htmlFor="contrast"
                  hint="Raise if grass or shadows are mistaken for paint."
                >
                  <Input
                    id="contrast"
                    type="number"
                    min="5"
                    max="150"
                    step="1"
                    value={contrast}
                    onChange={(event) => setContrast(event.target.value)}
                  />
                </Field>
                <Field
                  label="Minimum brightness"
                  htmlFor="v-min"
                  hint="Lower for dusk or shaded roads."
                >
                  <Input
                    id="v-min"
                    type="number"
                    min="0"
                    max="255"
                    step="1"
                    value={vMin}
                    onChange={(event) => setVMin(event.target.value)}
                  />
                </Field>
                <Field
                  label="Maximum saturation"
                  htmlFor="s-max"
                  hint="Keeps green grass out of the paint mask."
                >
                  <Input
                    id="s-max"
                    type="number"
                    min="0"
                    max="255"
                    step="1"
                    value={sMax}
                    onChange={(event) => setSMax(event.target.value)}
                  />
                </Field>
                <Field
                  label="Top-edge dash index"
                  htmlFor="dash-index"
                  hint="The top edge is placed at the end of this dash."
                >
                  <Input
                    id="dash-index"
                    type="number"
                    min="1"
                    max="20"
                    step="1"
                    value={dashIndex}
                    onChange={(event) => setDashIndex(event.target.value)}
                  />
                </Field>
                <Field
                  label="Edge inset"
                  htmlFor="inset"
                  hint="0 keeps the sides exactly on the inner paint edge."
                >
                  <Input
                    id="inset"
                    type="number"
                    min="0"
                    max="0.25"
                    step="0.01"
                    value={inset}
                    onChange={(event) => setInset(event.target.value)}
                  />
                </Field>
                <Field
                  label="Max side asymmetry"
                  htmlFor="max-asym"
                  hint="Drops a neighbouring lane's line when much wider."
                >
                  <Input
                    id="max-asym"
                    type="number"
                    min="1"
                    max="5"
                    step="0.1"
                    value={maxAsym}
                    onChange={(event) => setMaxAsym(event.target.value)}
                  />
                </Field>
              </div>
            </div>

            {autoResult && (
              <div className="space-y-4">
                <Alert
                  variant={
                    autoResult.status === "success"
                      ? "success"
                      : autoResult.status === "low_confidence"
                        ? "warning"
                        : "destructive"
                  }
                >
                  <AlertTitle>
                    Status: {autoResult.status.replace("_", " ")}
                    {autoResult.confidence != null &&
                      ` · confidence ${autoResult.confidence.toFixed(2)}`}
                  </AlertTitle>
                  <AlertDescription className="space-y-1">
                    {autoResult.reason && <div>{autoResult.reason}</div>}
                    {autoResult.guide && (
                      <div>
                        Left {autoResult.guide.left_line?.type ?? "n/a"} · Right{" "}
                        {autoResult.guide.right_line?.type ?? "n/a"} · y{" "}
                        {autoResult.guide.y_top ?? "–"}–{autoResult.guide.y_bot ?? "–"}
                      </div>
                    )}
                  </AlertDescription>
                </Alert>

                {autoResult.corners && (
                  <div className="space-y-2">
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                      Detected corners (original pixels)
                    </div>
                    <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-sm">
                      {autoResult.corners.map((corner, index) => (
                        <div key={CORNER_LABELS[index]} className="contents">
                          <dt className="text-muted-foreground">{CORNER_LABELS[index]}</dt>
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
                  <div className="flex flex-wrap gap-2">
                    {autoResult.corners && (
                      <>
                        <Button
                          type="button"
                          variant="secondary"
                          onClick={useAutomaticCorners}
                        >
                          Use these corners in manual mode
                        </Button>
                        <Button
                          type="button"
                          onClick={() => runAutomatic(true)}
                          disabled={autoBusy}
                        >
                          Generate anyway (force)
                        </Button>
                      </>
                    )}
                    <Button
                      type="button"
                      variant="ghost"
                      onClick={() => setMethod("manual")}
                    >
                      Switch to manual selection
                    </Button>
                  </div>
                )}

                {autoResult.bev_url && (
                  <div className="flex flex-col gap-2 border-t pt-4 sm:flex-row sm:items-center sm:justify-between">
                    <div className="text-xs text-muted-foreground">
                      Review the corners and images above before continuing.
                    </div>
                    <Button type="button" onClick={onNext}>
                      <IconArrowRight /> Continue to bird's-eye view
                    </Button>
                  </div>
                )}
              </div>
            )}

            {!autoResult && (
              <Alert variant="info">
                <AlertDescription>
                  Run automatic detection to see the detected lane boundaries and
                  proposed trapezium. If it fails or is uncertain, switch to manual.
                </AlertDescription>
              </Alert>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  );
}

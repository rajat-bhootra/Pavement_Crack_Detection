import { useEffect, useRef, useState } from "react";
import type { Analysis, Results, SegmentationItem } from "../types";
import { api, reportUrl } from "../services/api";
import {
  classBadge,
  className as classLabel,
  formatArea,
  formatMeters,
  formatMillimetres,
  formatNumber,
  formatPx,
} from "../lib/format";
import { ImageCard } from "./ImageCard";
import { Alert, AlertDescription } from "./ui/alert";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "./ui/card";
import { Spinner } from "./ui/spinner";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "./ui/table";
import { IconDownload } from "./icons";

interface Props {
  analysis: Analysis;
  onAnalysis: (analysis: Analysis) => void;
  onError: (error: unknown) => void;
  onNewAnalysis: () => void;
}

function lengthMetric(item: SegmentationItem): string {
  const measurement = item.measurement;
  if (!measurement) return "—";
  const lengthMeaningful =
    measurement.emphasis?.length_meaningful ??
    (item.class_name === "longitudinal_crack" ||
      item.class_name === "transverse_crack");
  if (!lengthMeaningful) return "—";
  return measurement.calibration_status === "calibrated"
    ? formatMeters(measurement.physical_main_path_m ?? measurement.physical_length_m)
    : formatPx(measurement.main_path_length_px ?? measurement.skeleton_length_px);
}

function widthMetric(item: SegmentationItem): string {
  const measurement = item.measurement;
  if (!measurement) return "—";
  if (measurement.emphasis?.length_meaningful) {
    return measurement.calibration_status === "calibrated"
      ? formatMillimetres(measurement.physical_mean_width_mm)
      : formatPx(measurement.mean_width_px);
  }
  return formatPx(measurement.equivalent_diameter_px);
}

function areaMetric(item: SegmentationItem): string {
  const measurement = item.measurement;
  if (!measurement) return "—";
  return measurement.calibration_status === "calibrated"
    ? formatArea(measurement.physical_area_m2)
    : `${formatNumber(measurement.mask_area_px, 0)} px²`;
}

function typicalWidthMetric(rows: SegmentationItem[], calibrated: boolean): string {
  const values = rows
    .map((item) =>
      calibrated
        ? item.measurement?.physical_mean_width_mm
        : item.measurement?.mean_width_px,
    )
    .filter((value): value is number => typeof value === "number" && Number.isFinite(value));
  if (values.length === 0) return "—";
  const average = values.reduce((total, value) => total + value, 0) / values.length;
  return calibrated ? formatMillimetres(average) : formatPx(average);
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
      <Card>
        <CardContent className="flex items-center gap-3 p-6">
          <Spinner className="h-5 w-5 text-primary" />
          <div>
            <strong className="text-sm">Building results…</strong>
            <div className="text-xs text-muted-foreground">
              Finalising measurements and summaries.
            </div>
          </div>
        </CardContent>
      </Card>
    );
  }

  if (!results) {
    return (
      <Card>
        <CardContent className="space-y-4 p-5">
          <Alert variant="destructive">
            <AlertDescription>
              {localError ?? "Results could not be generated for this analysis."}
            </AlertDescription>
          </Alert>
          <Button type="button" variant="secondary" onClick={onNewAnalysis}>
            Start a new analysis
          </Button>
        </CardContent>
      </Card>
    );
  }

  const summary = results.summary;
  const calibrated = summary.calibration_status === "calibrated";
  const totals = summary.measurement_summary ?? {};
  const totalLength = totals.total_main_path_m ?? totals.total_length_m ?? null;
  const totalArea = calibrated ? totals.total_area_m2 : totals.total_area_px;
  const visuals = results.visualizations;
  const segmented = results.rows.filter((item) => item.combined_url);

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <div className="space-y-1">
            <CardTitle>Analysis results</CardTitle>
            <CardDescription>{summary.original_filename}</CardDescription>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Button asChild variant="secondary" size="sm">
              <a
                href={reportUrl(analysis.analysis_id, "csv")}
                target="_blank"
                rel="noreferrer"
              >
                <IconDownload /> CSV
              </a>
            </Button>
            <Button asChild variant="secondary" size="sm">
              <a
                href={reportUrl(analysis.analysis_id, "json")}
                target="_blank"
                rel="noreferrer"
              >
                <IconDownload /> JSON
              </a>
            </Button>
          </div>
        </CardHeader>
        <CardContent>
          <div className="grid gap-3 sm:grid-cols-3">
            <div className="rounded-lg border bg-muted/20 p-3">
              <span className="text-[11px] font-medium uppercase tracking-wide text-muted-foreground">
                Total length
              </span>
              <strong className="mt-1 block text-lg tracking-tight">
                {calibrated
                  ? formatMeters(totalLength)
                  : `${formatNumber(totals.total_length_px, 1)} px`}
              </strong>
            </div>
            <div className="rounded-lg border bg-muted/20 p-3">
              <span className="text-[11px] font-medium uppercase tracking-wide text-muted-foreground">
                Total area
              </span>
              <strong className="mt-1 block text-lg tracking-tight">
                {calibrated
                  ? formatArea(totalArea)
                  : `${formatNumber(totalArea, 0)} px²`}
              </strong>
            </div>
            <div className="rounded-lg border bg-muted/20 p-3">
              <span className="text-[11px] font-medium uppercase tracking-wide text-muted-foreground">
                Typical width
              </span>
              <strong className="mt-1 block text-lg tracking-tight">
                {typicalWidthMetric(results.rows, calibrated)}
              </strong>
            </div>
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Processing images</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid gap-3 md:grid-cols-2">
            <ImageCard
              title="Original photo"
              src={visuals.original_url}
              emptyText="Original photo not available"
            />
            <ImageCard
              title="Homography preview"
              src={visuals.homography_preview_url}
              emptyText="Homography preview not available"
            />
            <ImageCard
              title="Bird's-eye view"
              src={visuals.bev_url}
              emptyText="Bird's-eye view not available"
            />
            <ImageCard
              title="YOLO detections"
              src={visuals.yolo_url}
              emptyText="Detection image not available"
            />
          </div>
          <ImageCard
            title="Segmentation overview"
            src={visuals.sam_overview_url}
            emptyText="Segmentation overview not available"
          />
          {segmented.length > 0 && (
            <>
              <h3 className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                Segmentation by detection
              </h3>
              <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
                {segmented.map((item) => (
                  <ImageCard
                    key={item.detection_id}
                    title={`#${item.detection_id} ${classLabel(item.class_id, item.class_name)}`}
                    src={item.combined_url}
                  />
                ))}
              </div>
            </>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <div className="space-y-1">
            <CardTitle>Measurements</CardTitle>
            <CardDescription>
              {results.rows.length} detection{results.rows.length === 1 ? "" : "s"}
            </CardDescription>
          </div>
        </CardHeader>
        <CardContent className="space-y-4">
          {results.rows.length === 0 ? (
            <div className="text-xs text-muted-foreground">No measurements are available.</div>
          ) : (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>#</TableHead>
                  <TableHead>Class</TableHead>
                  <TableHead>Length</TableHead>
                  <TableHead>Width</TableHead>
                  <TableHead>Area</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {results.rows.map((item) => (
                  <TableRow key={item.detection_id}>
                    <TableCell>#{item.detection_id}</TableCell>
                    <TableCell>
                      <Badge variant={classBadge(item.class_id)}>
                        {classLabel(item.class_id, item.class_name)}
                      </Badge>
                    </TableCell>
                    <TableCell>{lengthMetric(item)}</TableCell>
                    <TableCell>{widthMetric(item)}</TableCell>
                    <TableCell>{areaMetric(item)}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}

          <div className="flex justify-end">
            <Button type="button" variant="secondary" onClick={onNewAnalysis}>
              Start a new analysis
            </Button>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

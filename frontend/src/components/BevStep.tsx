import type { Analysis } from "../types";
import { formatNumber } from "../lib/format";
import { ImageCard } from "./ImageCard";
import { Alert, AlertDescription } from "./ui/alert";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
} from "./ui/card";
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
      <Card>
        <CardContent className="space-y-4 p-5">
          <Alert variant="destructive">
            <AlertDescription>
              No bird's-eye view exists yet. Generate one in the homography step.
            </AlertDescription>
          </Alert>
          <Button type="button" variant="secondary" onClick={onBack}>
            <IconArrowLeft /> Back to homography
          </Button>
        </CardContent>
      </Card>
    );
  }

  const calibrated = homography.calibration_status === "calibrated";

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle>Review the bird's-eye view</CardTitle>
          <Badge variant="outline">
            {homography.bev_width} × {homography.bev_height} px
          </Badge>
        </CardHeader>
        <CardContent className="space-y-5">
          <ImageCard
            title="Bird's-eye view"
            src={homography.bev_url}
            subtitle={`${homography.method} homography · ${homography.status}`}
          />

          {homography.method === "automatic" && homography.corners && (
            <div className="space-y-2">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                Corners used for this BEV
              </div>
              <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-sm">
                {CORNER_LABELS.map((label, index) => (
                  <div key={label} className="contents">
                    <dt className="text-muted-foreground">{label}</dt>
                    <dd>
                      ({homography.corners![index][0].toFixed(1)},{" "}
                      {homography.corners![index][1].toFixed(1)})
                    </dd>
                  </div>
                ))}
              </dl>
            </div>
          )}

          <div className="grid gap-5 md:grid-cols-2">
            <div className="space-y-2">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                Calibration
              </div>
              <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-2 text-sm">
                <dt className="text-muted-foreground">Status</dt>
                <dd>
                  <Badge
                    variant={
                      calibrated
                        ? "success"
                        : homography.calibration_status === "partial"
                          ? "warning"
                          : "secondary"
                    }
                  >
                    {homography.calibration_status}
                  </Badge>
                </dd>
                <dt className="text-muted-foreground">Real-world width</dt>
                <dd>
                  {homography.physical_width_m != null
                    ? `${homography.physical_width_m} m`
                    : "—"}
                </dd>
                <dt className="text-muted-foreground">Real-world length</dt>
                <dd>
                  {homography.physical_length_m != null
                    ? `${homography.physical_length_m} m`
                    : "—"}
                </dd>
                <dt className="text-muted-foreground">Scale X</dt>
                <dd>
                  {homography.scale_x_m_per_px != null
                    ? `${formatNumber(homography.scale_x_m_per_px, 5)} m/px`
                    : "—"}
                </dd>
                <dt className="text-muted-foreground">Scale Y</dt>
                <dd>
                  {homography.scale_y_m_per_px != null
                    ? `${formatNumber(homography.scale_y_m_per_px, 5)} m/px`
                    : "—"}
                </dd>
                <dt className="text-muted-foreground">Method</dt>
                <dd>{homography.method}</dd>
                {homography.confidence != null && (
                  <>
                    <dt className="text-muted-foreground">Auto confidence</dt>
                    <dd>{formatNumber(homography.confidence, 3)}</dd>
                  </>
                )}
              </dl>
            </div>
            <div className="space-y-4">
              {homography.notes.length > 0 && (
                <div className="space-y-2">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                    Notes
                  </div>
                  <ul className="list-disc space-y-1 pl-4 text-sm text-muted-foreground">
                    {homography.notes.map((note) => (
                      <li key={note}>{note}</li>
                    ))}
                  </ul>
                </div>
              )}
              <Alert variant="info">
                <IconInfo />
                <AlertDescription>
                  If the perspective is wrong, go back and adjust the four corners or
                  the physical dimensions.
                </AlertDescription>
              </Alert>
            </div>
          </div>

          <div className="flex flex-col gap-2 border-t pt-4 sm:flex-row sm:items-center sm:justify-between">
            <Button type="button" variant="secondary" onClick={onBack}>
              <IconArrowLeft /> Adjust homography
            </Button>
            <Button type="button" onClick={onNext}>
              <IconArrowRight /> Continue to detection
            </Button>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

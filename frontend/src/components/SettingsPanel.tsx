import { useEffect, useState } from "react";
import type { ModelSummary, Settings, SettingsResponse } from "../types";
import { api, ApiError } from "../services/api";
import { Alert, AlertDescription } from "./ui/alert";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
} from "./ui/card";
import { Input } from "./ui/input";
import { Label } from "./ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "./ui/select";
import { Slider } from "./ui/slider";
import { Spinner } from "./ui/spinner";
import { IconCheck, IconReset } from "./icons";

interface Props {
  onSaved: (settings: Settings) => void;
  onError: (error: unknown) => void;
}

const DEFAULTS: Settings = {
  default_model: "",
  confidence: 0.25,
  iou: 0.7,
  imgsz: 960,
  device: "auto",
  output_width: 1000,
  output_height: 1000,
  max_upload_bytes: 25 * 1024 * 1024,
  retention_days: 30,
};

export function SettingsPanel({ onSaved, onError }: Props) {
  const [settings, setSettings] = useState<Settings>(DEFAULTS);
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  const apply = (response: SettingsResponse) => {
    setSettings(response.settings);
    setModels(response.models);
  };

  useEffect(() => {
    api
      .getSettings()
      .then(apply)
      .catch((error) => {
        onError(error);
        setLocalError(error instanceof Error ? error.message : "Could not load settings");
      })
      .finally(() => setLoading(false));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const update = <K extends keyof Settings>(key: K, value: Settings[K]) => {
    setSaved(false);
    setSettings((current) => ({ ...current, [key]: value }));
  };

  const save = async () => {
    setSaving(true);
    setLocalError(null);
    setSaved(false);
    try {
      const response = await api.updateSettings({
        default_model: settings.default_model,
        confidence: settings.confidence,
        iou: settings.iou,
        imgsz: settings.imgsz,
        device: settings.device,
        output_width: settings.output_width,
        output_height: settings.output_height,
        retention_days: settings.retention_days,
      });
      setSettings(response.settings);
      setSaved(true);
      onSaved(response.settings);
    } catch (error) {
      if (error instanceof ApiError) setLocalError(error.message);
      onError(error);
    } finally {
      setSaving(false);
    }
  };

  const availableModels = models.filter((model) => model.has_checkpoint);

  return (
    <Card>
      <CardHeader>
        <CardTitle>Settings</CardTitle>
        {saved && (
          <Badge variant="success">
            <IconCheck width={12} height={12} /> Saved
          </Badge>
        )}
      </CardHeader>
      <CardContent className="space-y-5">
        {loading ? (
          <div className="flex items-center gap-2 p-6 text-sm text-muted-foreground">
            <Spinner /> Loading settings…
          </div>
        ) : (
          <>
            <div className="grid gap-5 md:grid-cols-2">
              <div className="space-y-1.5">
                <Label htmlFor="default-model">Default YOLO model</Label>
                <Select
                  value={settings.default_model || undefined}
                  onValueChange={(value) => update("default_model", value)}
                  disabled={availableModels.length === 0}
                >
                  <SelectTrigger id="default-model">
                    <SelectValue placeholder="No models available" />
                  </SelectTrigger>
                  <SelectContent>
                    {availableModels.map((model) => (
                      <SelectItem key={model.id} value={model.id}>
                        {model.name}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="default-device">Default device</Label>
                <Select
                  value={settings.device}
                  onValueChange={(value) => update("device", value)}
                >
                  <SelectTrigger id="default-device">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="auto">Automatic</SelectItem>
                    <SelectItem value="cuda:0">CUDA GPU</SelectItem>
                    <SelectItem value="cpu">CPU</SelectItem>
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <Label>Default confidence</Label>
                  <span className="font-mono text-xs text-muted-foreground">
                    {settings.confidence.toFixed(2)}
                  </span>
                </div>
                <Slider
                  min={0.05}
                  max={0.95}
                  step={0.05}
                  value={[settings.confidence]}
                  onValueChange={([value]) => update("confidence", value)}
                  aria-label="Default confidence"
                />
              </div>

              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <Label>Default NMS IoU</Label>
                  <span className="font-mono text-xs text-muted-foreground">
                    {settings.iou.toFixed(2)}
                  </span>
                </div>
                <Slider
                  min={0.1}
                  max={0.95}
                  step={0.05}
                  value={[settings.iou]}
                  onValueChange={([value]) => update("iou", value)}
                  aria-label="Default NMS IoU"
                />
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="default-imgsz">Default inference size (px)</Label>
                <Select
                  value={String(settings.imgsz)}
                  onValueChange={(value) => update("imgsz", Number(value))}
                >
                  <SelectTrigger id="default-imgsz">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="640">640</SelectItem>
                    <SelectItem value="960">960</SelectItem>
                    <SelectItem value="1280">1280</SelectItem>
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="retention">Retention (days)</Label>
                <Input
                  id="retention"
                  type="number"
                  min={0}
                  max={3650}
                  value={settings.retention_days}
                  onChange={(event) => update("retention_days", Number(event.target.value))}
                />
                <p className="text-[11px] leading-relaxed text-muted-foreground">
                  0 disables automatic cleanup
                </p>
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="output-width">Default BEV output width (px)</Label>
                <Input
                  id="output-width"
                  type="number"
                  min={64}
                  max={3000}
                  value={settings.output_width}
                  onChange={(event) => update("output_width", Number(event.target.value))}
                />
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="output-height">Default BEV output height (px)</Label>
                <Input
                  id="output-height"
                  type="number"
                  min={64}
                  max={3000}
                  value={settings.output_height}
                  onChange={(event) => update("output_height", Number(event.target.value))}
                />
                <p className="text-[11px] leading-relaxed text-muted-foreground">
                  Derived from physical aspect ratio when both dimensions are supplied.
                </p>
              </div>
            </div>

            {localError && (
              <Alert variant="destructive">
                <AlertDescription>{localError}</AlertDescription>
              </Alert>
            )}

            <div className="flex flex-col gap-2 border-t pt-4 sm:flex-row sm:items-center sm:justify-between">
              <Button
                type="button"
                variant="ghost"
                onClick={() => {
                  setSettings(DEFAULTS);
                  setSaved(false);
                }}
              >
                <IconReset /> Reset form to defaults
              </Button>
              <Button type="button" onClick={save} disabled={saving}>
                {saving ? <Spinner /> : <IconCheck />}
                {saving ? "Saving…" : "Save settings"}
              </Button>
            </div>
          </>
        )}
      </CardContent>
    </Card>
  );
}

export const CLASS_NAMES: Record<number, string> = {
  0: "Longitudinal crack",
  1: "Transverse crack",
  2: "Alligator crack",
  3: "Pothole",
};

export const CLASS_OPTIONS = Object.entries(CLASS_NAMES).map(([id, name]) => ({
  id: Number(id),
  name,
}));

export type ClassBadgeVariant = "info" | "purple" | "warning" | "success";

const CLASS_BADGES: ClassBadgeVariant[] = ["info", "purple", "warning", "success"];

export function className(classId: number, fallback?: string | null): string {
  return fallback || CLASS_NAMES[classId] || `Class ${classId}`;
}

export function classBadge(classId: number): ClassBadgeVariant {
  return CLASS_BADGES[classId] ?? "info";
}

export function formatNumber(
  value: number | null | undefined,
  digits = 2,
  fallback = "—",
): string {
  if (value == null || Number.isNaN(value)) return fallback;
  return value.toFixed(digits);
}

export function formatPercent(
  value: number | null | undefined,
  digits = 1,
  fallback = "—",
): string {
  if (value == null || Number.isNaN(value)) return fallback;
  return `${(value * 100).toFixed(digits)}%`;
}

export function formatPx(value: number | null | undefined): string {
  return value == null ? "—" : `${value.toFixed(1)} px`;
}

export function formatMeters(value: number | null | undefined): string {
  return value == null ? "—" : `${value.toFixed(3)} m`;
}

export function formatMillimetres(value: number | null | undefined): string {
  return value == null ? "—" : `${value.toFixed(1)} mm`;
}

export function formatArea(value: number | null | undefined): string {
  return value == null ? "—" : `${value.toFixed(3)} m²`;
}

export function formatDate(value: string | null | undefined): string {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${bytes} B`;
}

import type { Health } from "../types";
import {
  IconCube,
  IconHistory,
  IconPavement,
  IconPlus,
  IconSettings,
} from "./icons";

export type View = "new" | "analyses" | "models" | "settings";

interface Props {
  view: View;
  onChange: (view: View) => void;
  health: Health | null;
}

const items: { id: View; label: string; icon: typeof IconPlus }[] = [
  { id: "new", label: "New analysis", icon: IconPlus },
  { id: "analyses", label: "Previous analyses", icon: IconHistory },
  { id: "models", label: "Model information", icon: IconCube },
  { id: "settings", label: "Settings", icon: IconSettings },
];

export function Sidebar({ view, onChange, health }: Props) {
  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-mark">
          <IconPavement width={20} height={20} />
        </div>
        <div>
          <div className="brand-title">Pavement AI</div>
          <div className="brand-subtitle">Crack Detection &amp; Measurement</div>
        </div>
      </div>

      <nav className="nav">
        <div className="nav-label">Workspace</div>
        {items.map((item) => {
          const Icon = item.icon;
          return (
            <button
              key={item.id}
              type="button"
              className={`nav-item ${view === item.id ? "active" : ""}`}
              onClick={() => onChange(item.id)}
            >
              <Icon />
              {item.label}
            </button>
          );
        })}
      </nav>
    </aside>
  );
}
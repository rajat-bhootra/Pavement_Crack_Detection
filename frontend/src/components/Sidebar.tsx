import { cn } from "../lib/utils";
import { Badge } from "./ui/badge";
import { Separator } from "./ui/separator";
import { IconHistory, IconPavement, IconPlus, IconSettings } from "./icons";

export type View = "new" | "analyses" | "settings";

interface Props {
  view: View;
  onChange: (view: View) => void;
}

const items: { id: View; label: string; icon: typeof IconPlus }[] = [
  { id: "new", label: "New analysis", icon: IconPlus },
  { id: "analyses", label: "Previous analyses", icon: IconHistory },
  { id: "settings", label: "Settings", icon: IconSettings },
];

export function Sidebar({ view, onChange }: Props) {
  return (
    <aside className="flex w-full shrink-0 flex-col gap-4 border-b bg-card p-4 lg:fixed lg:inset-y-0 lg:left-0 lg:z-40 lg:w-64 lg:border-b-0 lg:border-r lg:p-5">
      <div className="flex items-center gap-3 px-1">
        <div className="grid h-9 w-9 shrink-0 place-items-center rounded-lg bg-gradient-to-br from-blue-600 to-sky-500 text-white shadow-sm">
          <IconPavement width={20} height={20} />
        </div>
        <div className="min-w-0">
          <div className="text-sm font-bold tracking-tight">Pavement AI</div>
          <div className="truncate text-[11px] text-muted-foreground">
            Crack Detection &amp; Measurement
          </div>
        </div>
      </div>

      <Separator className="hidden lg:block" />

      <nav className="grid grid-cols-3 gap-1 lg:flex lg:flex-col">
        <div className="hidden px-2 pb-1 text-[10px] font-semibold uppercase tracking-wider text-muted-foreground lg:block">
          Workspace
        </div>
        {items.map((item) => {
          const Icon = item.icon;
          const active = view === item.id;
          return (
            <button
              key={item.id}
              type="button"
              className={cn(
                "flex flex-col items-center justify-center gap-1 rounded-lg px-2 py-2 text-center text-[11px] font-medium leading-tight transition-colors lg:flex-row lg:justify-start lg:gap-2.5 lg:px-3 lg:text-sm lg:leading-normal",
                active
                  ? "bg-primary/10 text-primary"
                  : "text-muted-foreground hover:bg-accent hover:text-foreground",
              )}
              onClick={() => onChange(item.id)}
            >
              <Icon className="h-4 w-4" />
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>
    </aside>
  );
}

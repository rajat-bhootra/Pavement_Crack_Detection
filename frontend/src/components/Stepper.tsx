import { cn } from "../lib/utils";
import { IconCheck } from "./icons";

interface Props {
  steps: string[];
  current: number;
  completed: number[];
  enabledUpTo: number;
  onSelect: (index: number) => void;
}

export function Stepper({ steps, current, completed, enabledUpTo, onSelect }: Props) {
  return (
    <div className="grid grid-cols-3 gap-1 sm:flex sm:items-center" role="list">
      {steps.map((label, index) => {
        const done = completed.includes(index) && index !== current;
        const active = index === current;
        const enabled = index <= enabledUpTo;
        return (
          <div key={label} className="flex min-w-0 items-center gap-1">
            <button
              type="button"
              role="listitem"
              aria-current={active ? "step" : undefined}
              className={cn(
                "flex min-w-0 flex-1 items-center gap-1 rounded-lg px-1 py-1.5 text-left text-[10px] font-medium transition-colors sm:flex-none sm:gap-2 sm:px-2.5 sm:py-2 sm:text-xs md:px-3",
                active && "bg-primary/10 text-primary",
                done && !active && "text-emerald-600 dark:text-emerald-300",
                !active && !done && "text-muted-foreground",
                enabled
                  ? "hover:bg-accent hover:text-foreground"
                  : "cursor-not-allowed opacity-45",
              )}
              disabled={!enabled}
              onClick={() => onSelect(index)}
            >
              <span
                className={cn(
                  "grid h-5 w-5 shrink-0 place-items-center rounded-full border text-[10px] font-semibold sm:h-6 sm:w-6 sm:text-[11px]",
                  active && "border-primary bg-primary text-primary-foreground",
                  done && !active &&
                    "border-emerald-500/30 bg-emerald-500/10 text-emerald-600 dark:text-emerald-300",
                  !active && !done && "border-border bg-background",
                )}
              >
                {done ? <IconCheck width={12} height={12} /> : index + 1}
              </span>
              <span className="truncate">{label}</span>
            </button>
            {index < steps.length - 1 && (
              <span className="hidden h-px w-4 shrink-0 rounded-full bg-border sm:block sm:w-7" />
            )}
          </div>
        );
      })}
    </div>
  );
}

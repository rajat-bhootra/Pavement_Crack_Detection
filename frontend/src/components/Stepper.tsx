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
    <div className="stepper" role="list">
      {steps.map((label, index) => {
        const done = completed.includes(index) && index !== current;
        const active = index === current;
        const enabled = index <= enabledUpTo;
        return (
          <div key={label} style={{ display: "contents" }}>
            <button
              type="button"
              role="listitem"
              className={`step ${active ? "active" : ""} ${done ? "done" : ""}`}
              disabled={!enabled}
              onClick={() => onSelect(index)}
            >
              <span className="step-dot">
                {done ? <IconCheck width={13} height={13} /> : index + 1}
              </span>
              <span className="step-label">{label}</span>
            </button>
            {index < steps.length - 1 && <span className="step-connector" />}
          </div>
        );
      })}
    </div>
  );
}

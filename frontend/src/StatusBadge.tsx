import { STATUS_LABELS, type Status } from "./api";
import { IconCheck, IconClock, IconX } from "./icons";

const ICONS = { pending_review: IconClock, compliant: IconCheck, non_compliant: IconX };

// Status colours are reserved for the conformity status and always come with an icon + label.
export function StatusBadge({ status }: { status: Status }) {
  const Icon = ICONS[status];
  return (
    <span className={`status status-${status}`}>
      <Icon />
      {STATUS_LABELS[status]}
    </span>
  );
}

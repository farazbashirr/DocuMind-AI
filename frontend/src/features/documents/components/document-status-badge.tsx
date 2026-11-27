import { AlertCircle, CheckCircle2, Clock, Loader2 } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import type { DocumentStatus } from "@/types/api";

const CONFIG: Record<
  DocumentStatus,
  { label: string; variant: "secondary" | "warning" | "success" | "destructive"; icon: typeof Clock }
> = {
  queued: { label: "Queued", variant: "secondary", icon: Clock },
  processing: { label: "Processing", variant: "warning", icon: Loader2 },
  ready: { label: "Ready", variant: "success", icon: CheckCircle2 },
  failed: { label: "Failed", variant: "destructive", icon: AlertCircle },
  deleting: { label: "Deleting", variant: "warning", icon: Clock },
};

export function DocumentStatusBadge({ status }: { status: DocumentStatus }) {
  const config = CONFIG[status] ?? CONFIG.queued;
  const Icon = config.icon;
  return (
    <Badge variant={config.variant}>
      <Icon className={status === "processing" ? "size-3 animate-spin" : "size-3"} />
      {config.label}
    </Badge>
  );
}

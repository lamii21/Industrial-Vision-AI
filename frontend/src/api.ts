// Client of the FastAPI backend (/api is proxied to http://localhost:8000 by Vite).

export type Status = "pending_review" | "compliant" | "non_compliant";

export interface Inspection {
  id: number;
  created_at: string;
  original_filename: string;
  sha256: string;
  width: number;
  height: number;
  resized: boolean;
  model_experiment: string;
  model_run: string;
  model_architecture: string;
  predicted_class: string;
  confidence: number;
  probabilities: Record<string, number>;
  warnings: string[];
  status: Status;
  reviewed_class: string | null;
  reviewer: string | null;
  reviewed_at: string | null;
  review_comment: string | null;
}

export interface ModelInfo {
  experiment: string;
  run: string;
  seed: number;
  architecture: string;
  parameters: number;
  validation_accuracy: number;
  classes: string[];
  disclaimer: string;
}

export interface Stats {
  total: number;
  by_status: Record<Status, number>;
  by_predicted_class: Record<string, number>;
  reviewed: number;
  agreement_rate: number | null;
}

export interface LocalizationBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  score: number;
}

export interface Localization {
  class_name: string;
  image_size: number;
  boxes: LocalizationBox[];
  method: string;
}

export interface ReviewInput {
  status: Exclude<Status, "pending_review">;
  reviewed_class: string;
  reviewer: string;
  comment?: string;
}

export const CLASS_LABELS: Record<string, string> = {
  crazing: "Craquelures",
  inclusion: "Inclusion",
  patches: "Taches",
  pitted_surface: "Surface piquée",
  "rolled-in_scale": "Calamine incrustée",
  scratches: "Rayures",
};

export const STATUS_LABELS: Record<Status, string> = {
  pending_review: "En attente de revue",
  compliant: "Conforme",
  non_compliant: "Non conforme",
};

export const label = (c: string) => CLASS_LABELS[c] ?? c;

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  if (!r.ok) {
    let detail = `${r.status} ${r.statusText}`;
    try {
      const body = await r.json();
      if (body?.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* no JSON body */
    }
    throw new Error(detail);
  }
  return r.json() as Promise<T>;
}

export const api = {
  model: () => request<ModelInfo>("/api/model"),
  stats: () => request<Stats>("/api/stats"),
  list: (params: { status?: Status | ""; limit?: number; offset?: number }) => {
    const q = new URLSearchParams();
    if (params.status) q.set("status", params.status);
    q.set("limit", String(params.limit ?? 50));
    q.set("offset", String(params.offset ?? 0));
    return request<{ total: number; items: Inspection[] }>(`/api/inspections?${q}`);
  },
  get: (id: number) => request<Inspection>(`/api/inspections/${id}`),
  upload: (file: File) => {
    const body = new FormData();
    body.append("file", file);
    return request<Inspection>("/api/inspections", { method: "POST", body });
  },
  review: (id: number, input: ReviewInput) =>
    request<Inspection>(`/api/inspections/${id}/review`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input),
    }),
  localization: (id: number, cls: string) =>
    request<Localization>(`/api/inspections/${id}/localization?class_name=${encodeURIComponent(cls)}`),
  reportUrl: (kind: "html" | "csv", status: Status | "") =>
    `/api/reports/quality.${kind}${status ? `?status=${encodeURIComponent(status)}` : ""}`,
  imageUrl: (id: number) => `/api/inspections/${id}/image`,
  gradcamUrl: (id: number, cls: string) => `/api/inspections/${id}/gradcam?class_name=${encodeURIComponent(cls)}`,
};

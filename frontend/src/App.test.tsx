import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { InspectionDetail } from "./InspectionDetail";
import type { Inspection } from "./api";

const CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"];
const inspection: Inspection = {
  id: 7,
  created_at: "2026-11-28T10:00:00Z",
  original_filename: "part.png",
  sha256: "x",
  width: 200,
  height: 200,
  resized: false,
  model_experiment: "mobilenetv2_ft",
  model_run: "seed_42",
  model_architecture: "mobilenetv2",
  predicted_class: "scratches",
  confidence: 0.9,
  probabilities: Object.fromEntries(CLASSES.map((c) => [c, c === "scratches" ? 0.9 : 0.02])),
  warnings: [],
  status: "pending_review",
  reviewed_class: null,
  reviewer: null,
  reviewed_at: null,
  review_comment: null,
};

const json = (body: unknown, status = 200) => Promise.resolve(new Response(JSON.stringify(body), { status }));

afterEach(() => vi.restoreAllMocks());

describe("InspectionDetail", () => {
  it("keeps prediction and conformity status separate", () => {
    render(<InspectionDetail inspection={inspection} classes={CLASSES} onUpdated={() => {}} />);
    expect(screen.getByText("Prédiction du modèle")).toBeInTheDocument();
    expect(screen.getByText("En attente de revue")).toBeInTheDocument();
    expect(screen.getByAltText("Grad-CAM Rayures")).toHaveAttribute(
      "src",
      "/api/inspections/7/gradcam?class_name=scratches",
    );
  });

  it("requires an operator name before submitting a review", () => {
    const fetchMock = vi.spyOn(globalThis, "fetch");
    render(<InspectionDetail inspection={inspection} classes={CLASSES} onUpdated={() => {}} />);
    fireEvent.click(screen.getByRole("button", { name: "Non conforme" }));
    expect(screen.getByRole("alert")).toHaveTextContent("opérateur");
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("sends the operator decision", async () => {
    const reviewed = {
      ...inspection,
      status: "non_compliant",
      reviewed_class: "scratches",
      reviewer: "Alice",
      reviewed_at: "2026-11-28T10:05:00Z",
    };
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(() => json(reviewed));
    const onUpdated = vi.fn();
    render(<InspectionDetail inspection={inspection} classes={CLASSES} onUpdated={onUpdated} />);
    fireEvent.change(screen.getByLabelText("Opérateur"), { target: { value: "Alice" } });
    fireEvent.click(screen.getByRole("button", { name: "Non conforme" }));
    await waitFor(() => expect(onUpdated).toHaveBeenCalledWith(reviewed));
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/inspections/7/review");
    expect(JSON.parse(init!.body as string)).toEqual({
      status: "non_compliant",
      reviewed_class: "scratches",
      reviewer: "Alice",
    });
  });

  it("shows a resize warning", () => {
    render(
      <InspectionDetail
        inspection={{ ...inspection, resized: true, warnings: ["image resized"] }}
        classes={CLASSES}
        onUpdated={() => {}}
      />,
    );
    expect(screen.getByRole("alert")).toHaveTextContent("image resized");
  });
});

describe("App", () => {
  it("shows the disclaimer once the model is loaded", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(() =>
      json({
        experiment: "mobilenetv2_ft",
        run: "seed_42",
        seed: 42,
        architecture: "mobilenetv2",
        parameters: 1,
        validation_accuracy: 1,
        classes: CLASSES,
        disclaimer: "",
      }),
    );
    render(<App />);
    expect(await screen.findByRole("note")).toHaveTextContent("pas une décision de conformité");
  });

  it("reports an unreachable backend", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(() => json({ detail: "down" }, 503));
    render(<App />);
    expect(await screen.findByRole("alert")).toHaveTextContent("Backend indisponible");
  });
});

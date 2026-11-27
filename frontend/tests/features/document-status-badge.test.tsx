import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { DocumentStatusBadge } from "@/features/documents/components/document-status-badge";

describe("DocumentStatusBadge", () => {
  it("renders the human readable status", () => {
    render(<DocumentStatusBadge status="ready" />);
    expect(screen.getByText("Ready")).toBeInTheDocument();
  });

  it("renders failed documents distinctly", () => {
    render(<DocumentStatusBadge status="failed" />);
    expect(screen.getByText("Failed")).toBeInTheDocument();
  });

  it("renders pending deletion distinctly", () => {
    render(<DocumentStatusBadge status="deleting" />);
    expect(screen.getByText("Deleting")).toBeInTheDocument();
  });
});

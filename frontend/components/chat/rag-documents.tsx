"use client";

import {
  AlertCircleIcon,
  FileTextIcon,
  Loader2Icon,
  XIcon,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { toast } from "sonner";
import useSWR, { useSWRConfig } from "swr";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";

export type RagDocument = {
  doc_id: string;
  filename: string;
  pages: number | null;
  chunks: number | null;
  state: "processing" | "ready" | "failed";
  stage: string;
  error: string | null;
  is_sample: boolean;
};

export const DOCUMENTS_KEY = `${process.env.NEXT_PUBLIC_BASE_PATH ?? ""}/api/rag/documents`;

const fetcher = async (url: string): Promise<RagDocument[]> => {
  const res = await fetch(url);
  if (!res.ok) {
    return [];
  }
  return res.json();
};

export function useRagDocuments() {
  const [polling, setPolling] = useState(false);
  const swr = useSWR<RagDocument[]>(DOCUMENTS_KEY, fetcher, {
    // Every mounted copy shares one request per interval thanks to deduping; a manual
    // setInterval + mutate() per copy fetched once per copy.
    dedupingInterval: 1000,
    refreshInterval: polling ? 2000 : 0,
    revalidateOnFocus: true,
  });
  const processing = swr.data?.some((d) => d.state === "processing") ?? false;

  // Poll while a document is still being processed, so its chip turns ready.
  useEffect(() => {
    setPolling(processing);
  }, [processing]);

  return swr;
}

/** Uploads a PDF to the RAG API through Next.js. Returns true when accepted. */
export function useUploadPdf() {
  const { mutate } = useSWRConfig();
  return useCallback(
    async (file: File) => {
      if (
        file.type !== "application/pdf" &&
        !file.name.toLowerCase().endsWith(".pdf")
      ) {
        toast.error("Only PDF files are supported.");
        return false;
      }
      const form = new FormData();
      form.append("file", file);
      const res = await fetch(DOCUMENTS_KEY, { body: form, method: "POST" });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        toast.error(data.detail ?? "Upload failed. Please try again.");
        return false;
      }
      toast.success(
        data.duplicate
          ? `${file.name} is already uploaded.`
          : `Processing ${file.name}...`
      );
      await mutate(DOCUMENTS_KEY);
      return true;
    },
    [mutate]
  );
}

function DocumentChip({ doc }: { doc: RagDocument }) {
  const { mutate } = useSWRConfig();

  const remove = useCallback(async () => {
    const res = await fetch(`${DOCUMENTS_KEY}/${doc.doc_id}`, {
      method: "DELETE",
    });
    if (res.ok) {
      toast.success(`Deleted ${doc.filename}`);
      await mutate(DOCUMENTS_KEY);
    } else {
      toast.error("Could not delete the document.");
    }
  }, [doc.doc_id, doc.filename, mutate]);

  const status =
    doc.state === "processing"
      ? `Processing: ${doc.stage}`
      : doc.state === "failed"
        ? `Failed: ${doc.error ?? "unknown error"}`
        : `${doc.pages ?? "?"} pages, ${doc.chunks ?? "?"} chunks${doc.is_sample ? " (sample)" : ""}`;

  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <div
          className={cn(
            "group flex h-7 shrink-0 items-center gap-1.5 rounded-lg border border-border/40 bg-card/50 pr-1 pl-2 text-[12px]",
            doc.state === "failed" && "border-destructive/40 text-destructive"
          )}
          data-testid="rag-document"
        >
          {doc.state === "processing" ? (
            <Loader2Icon className="size-3.5 animate-spin text-muted-foreground" />
          ) : doc.state === "failed" ? (
            <AlertCircleIcon className="size-3.5" />
          ) : (
            <FileTextIcon className="size-3.5 text-muted-foreground" />
          )}
          <span className="max-w-[18ch] truncate">{doc.filename}</span>
          {doc.is_sample ? (
            <span className="rounded bg-muted px-1 text-[10px] text-muted-foreground">
              sample
            </span>
          ) : (
            <button
              aria-label={`Delete ${doc.filename}`}
              className="rounded p-0.5 text-muted-foreground/60 opacity-0 transition-opacity hover:bg-muted hover:text-foreground group-hover:opacity-100"
              onClick={remove}
              type="button"
            >
              <XIcon className="size-3" />
            </button>
          )}
        </div>
      </TooltipTrigger>
      <TooltipContent side="top">{status}</TooltipContent>
    </Tooltip>
  );
}

/** The user's PDFs and the shared samples, shown above the message box. */
export function RagDocumentsBar() {
  const { data: docs } = useRagDocuments();
  if (!docs || docs.length === 0) {
    return (
      <p className="px-1 text-[12px] text-muted-foreground/70">
        No PDFs yet. Use the paperclip to upload one (up to 4 MB).
      </p>
    );
  }
  return (
    <div
      className="no-scrollbar flex w-full gap-2 overflow-x-auto px-1"
      data-testid="rag-documents"
    >
      {docs.map((d) => (
        <DocumentChip doc={d} key={d.doc_id} />
      ))}
    </div>
  );
}

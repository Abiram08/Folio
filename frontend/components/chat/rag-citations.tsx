"use client";

import { FileTextIcon, ImageIcon, ScanTextIcon } from "lucide-react";
import Image from "next/image";
import { useCallback, useState } from "react";
import {
  Sources,
  SourcesContent,
  SourcesTrigger,
} from "@/components/ai-elements/sources";
import { Badge } from "@/components/ui/badge";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  HoverCard,
  HoverCardContent,
  HoverCardTrigger,
} from "@/components/ui/hover-card";
import type { RagCitation, RagMeta } from "@/lib/types";

const base = process.env.NEXT_PUBLIC_BASE_PATH ?? "";

export function pageImageUrl(docId: string, page: number) {
  return `${base}/api/rag/documents/${docId}/pages/${page}`;
}

function SourceIcon({ source }: { source: string }) {
  if (source === "figure") {
    return <ImageIcon className="size-3.5 shrink-0" />;
  }
  if (source === "ocr") {
    return <ScanTextIcon className="size-3.5 shrink-0" />;
  }
  return <FileTextIcon className="size-3.5 shrink-0" />;
}

const SOURCE_LABEL: Record<string, string> = {
  figure: "chart description",
  ocr: "scanned page (OCR)",
  text: "text",
};

function CitationChip({
  citation: c,
  onOpen,
}: {
  citation: RagCitation;
  onOpen: (c: RagCitation) => void;
}) {
  const handleClick = useCallback(() => onOpen(c), [c, onOpen]);
  return (
    <HoverCard closeDelay={0} openDelay={150}>
      <HoverCardTrigger asChild>
        <button
          className="flex items-center gap-1.5 rounded-lg border border-border/50 bg-card/40 px-2.5 py-1.5 text-foreground text-xs transition-colors hover:bg-muted"
          onClick={handleClick}
          type="button"
        >
          <Badge
            className="h-4 rounded px-1 font-mono text-[10px]"
            variant="secondary"
          >
            {c.id}
          </Badge>
          <SourceIcon source={c.source} />
          <span className="max-w-[16ch] truncate">{c.filename}</span>
          <span className="text-muted-foreground">p. {c.page}</span>
        </button>
      </HoverCardTrigger>
      <HoverCardContent className="w-80 space-y-2 text-xs">
        <div className="flex items-center justify-between text-muted-foreground">
          <span className="truncate">
            {c.filename}, page {c.page}
          </span>
          <span>{SOURCE_LABEL[c.source] ?? c.source}</span>
        </div>
        {c.snippet ? (
          <p className="line-clamp-6 leading-relaxed">{c.snippet}</p>
        ) : null}
        <p className="text-muted-foreground">Click to view the page.</p>
      </HoverCardContent>
    </HoverCard>
  );
}

/** Cited pages under an answer. Hover for the passage, click for the full page. */
export function RagCitations({ citations }: { citations: RagCitation[] }) {
  const [open, setOpen] = useState<RagCitation | null>(null);
  const handleOpenChange = useCallback((v: boolean) => {
    if (!v) {
      setOpen(null);
    }
  }, []);

  return (
    <>
      <Sources data-testid="rag-citations" defaultOpen>
        <SourcesTrigger
          className="text-muted-foreground hover:text-foreground"
          count={citations.length}
        >
          <p className="font-medium">
            Cited {citations.length} {citations.length === 1 ? "page" : "pages"}
          </p>
        </SourcesTrigger>
        <SourcesContent className="flex-row flex-wrap">
          {citations.map((c) => (
            <CitationChip citation={c} key={c.id} onOpen={setOpen} />
          ))}
        </SourcesContent>
      </Sources>

      <Dialog onOpenChange={handleOpenChange} open={open !== null}>
        <DialogContent className="max-h-[90vh] max-w-3xl overflow-y-auto">
          <DialogHeader>
            <DialogTitle className="text-sm">
              {open?.filename}, page {open?.page}
            </DialogTitle>
          </DialogHeader>
          {open ? (
            <Image
              alt={`Page ${open.page} of ${open.filename}`}
              className="h-auto w-full rounded-md border"
              height={1600}
              src={pageImageUrl(open.doc_id, open.page)}
              unoptimized
              width={1200}
            />
          ) : null}
        </DialogContent>
      </Dialog>
    </>
  );
}

/** Small footer showing how the answer was produced: latency, cost and retries. */
export function RagMetaLine({ meta }: { meta: RagMeta }) {
  const parts = [`${meta.seconds.toFixed(1)} s`];
  if (meta.searchOnly) {
    parts.push("search only, no AI cost");
  } else {
    if (meta.tokens) {
      parts.push(`${meta.tokens.toLocaleString("en")} tokens`);
    }
    parts.push(`$${meta.costUsd.toFixed(4)}`);
    if (meta.keySource === "own") {
      parts.push("your key");
    }
  }
  if (meta.rewrites > 0) {
    parts.push("search rewritten once");
  }
  if (meta.refused) {
    parts.push("not found in your PDFs");
  }
  return (
    <p className="text-[11px] text-muted-foreground/70">{parts.join(" · ")}</p>
  );
}

import {
  ArrowRightIcon,
  FileTextIcon,
  ImageIcon,
  LayersIcon,
  MessageSquareQuoteIcon,
  ScanTextIcon,
  ShieldCheckIcon,
  UploadIcon,
} from "lucide-react";
import Link from "next/link";
import { FolioLogo } from "@/components/folio-logo";

const steps = [
  {
    body: "Drop in any PDF: reports, handbooks, scanned contracts. Text, scanned pages and charts are all read.",
    icon: UploadIcon,
    title: "Upload a PDF",
  },
  {
    body: "Pages are split into passages, embedded and indexed for both keyword and meaning search in a few seconds.",
    icon: LayersIcon,
    title: "It gets indexed",
  },
  {
    body: "Ask in plain language. Every answer cites the page it came from, and you can open that page to check.",
    icon: MessageSquareQuoteIcon,
    title: "Ask with citations",
  },
];

const features = [
  {
    body: "Each claim links to its page. An answer with no valid citation is never shown.",
    icon: FileTextIcon,
    title: "Page citations",
  },
  {
    body: "When your documents don't contain the answer, it says “I don't know” instead of guessing.",
    icon: ShieldCheckIcon,
    title: "Refuses to guess",
  },
  {
    body: "Scanned pages go through OCR, and charts get a written description so their numbers are searchable.",
    icon: ScanTextIcon,
    title: "OCR and chart reading",
  },
  {
    body: "BM25 and vector search are fused, then a cross-encoder reranks the passages before the model answers.",
    icon: ImageIcon,
    title: "Hybrid retrieval",
  },
];

const stack = [
  "LangGraph",
  "FastAPI",
  "Qdrant",
  "bge-small",
  "Cross-encoder rerank",
  "Inngest",
  "Next.js",
  "Claude",
];

export default function LandingPage() {
  return (
    <div className="min-h-dvh bg-background text-foreground">
      <header className="mx-auto flex max-w-6xl items-center justify-between px-6 py-5">
        <Link aria-label="Folio home" href="/">
          <FolioLogo />
        </Link>
        <nav className="flex items-center gap-6 text-muted-foreground text-sm">
          <a className="hidden hover:text-foreground sm:inline" href="#how">
            How it works
          </a>
          <a
            className="hidden hover:text-foreground sm:inline"
            href="#features"
          >
            Features
          </a>
          <Link
            className="rounded-md bg-foreground px-3.5 py-2 font-medium text-background text-sm transition-opacity hover:opacity-90"
            href="/chat"
            prefetch={false}
          >
            Open app
          </Link>
        </nav>
      </header>

      <main>
        <section className="mx-auto grid max-w-6xl items-center gap-12 px-6 pt-12 pb-20 md:pt-20 lg:grid-cols-2">
          <div className="flex flex-col gap-6">
            <span className="w-fit rounded-full border border-border px-3 py-1 text-muted-foreground text-xs">
              Answers only from your documents
            </span>
            <h1 className="text-balance font-semibold text-4xl tracking-tight md:text-5xl">
              Ask your PDFs. Get answers you can check.
            </h1>
            <p className="max-w-xl text-pretty text-lg text-muted-foreground">
              Upload a PDF and ask questions about it. Every answer cites the
              page it came from, and when the document doesn&apos;t say, it
              tells you so.
            </p>
            <div className="flex flex-wrap gap-3">
              <Link
                className="inline-flex items-center gap-2 rounded-md bg-foreground px-5 py-3 font-medium text-background transition-opacity hover:opacity-90"
                href="/chat"
                prefetch={false}
              >
                <UploadIcon className="size-4" />
                Upload a PDF
              </Link>
              <Link
                className="inline-flex items-center gap-2 rounded-md border border-border px-5 py-3 font-medium transition-colors hover:bg-muted"
                href="/chat?query=Which%20quarter%20had%20the%20highest%20sales%3F"
                prefetch={false}
              >
                Try the sample
                <ArrowRightIcon className="size-4" />
              </Link>
            </div>
            <p className="text-muted-foreground text-sm">
              No sign-up. You start as a guest and your documents stay private
              to your session.
            </p>
          </div>

          <ExampleChat />
        </section>

        <section className="border-border border-t bg-muted/30" id="how">
          <div className="mx-auto max-w-6xl px-6 py-20">
            <h2 className="font-semibold text-2xl tracking-tight md:text-3xl">
              How it works
            </h2>
            <ol className="mt-10 grid gap-6 md:grid-cols-3">
              {steps.map((step, i) => (
                <li
                  className="rounded-xl border border-border bg-background p-6"
                  key={step.title}
                >
                  <div className="flex items-center gap-3">
                    <span className="flex size-9 items-center justify-center rounded-lg bg-muted">
                      <step.icon className="size-4" />
                    </span>
                    <span className="text-muted-foreground text-sm">
                      Step {i + 1}
                    </span>
                  </div>
                  <h3 className="mt-4 font-medium text-lg">{step.title}</h3>
                  <p className="mt-2 text-muted-foreground text-sm leading-relaxed">
                    {step.body}
                  </p>
                </li>
              ))}
            </ol>
          </div>
        </section>

        <section className="mx-auto max-w-6xl px-6 py-20" id="features">
          <h2 className="font-semibold text-2xl tracking-tight md:text-3xl">
            Built to be trusted
          </h2>
          <div className="mt-10 grid gap-6 sm:grid-cols-2">
            {features.map((f) => (
              <div className="flex gap-4" key={f.title}>
                <span className="flex size-9 shrink-0 items-center justify-center rounded-lg border border-border">
                  <f.icon className="size-4" />
                </span>
                <div>
                  <h3 className="font-medium">{f.title}</h3>
                  <p className="mt-1 text-muted-foreground text-sm leading-relaxed">
                    {f.body}
                  </p>
                </div>
              </div>
            ))}
          </div>
          <div className="mt-14 flex flex-wrap gap-2">
            {stack.map((s) => (
              <span
                className="rounded-full border border-border px-3 py-1 text-muted-foreground text-xs"
                key={s}
              >
                {s}
              </span>
            ))}
          </div>
        </section>

        <section className="border-border border-t">
          <div className="mx-auto flex max-w-6xl flex-col items-start justify-between gap-6 px-6 py-16 md:flex-row md:items-center">
            <div>
              <h2 className="font-semibold text-2xl tracking-tight">
                Try it on your own document
              </h2>
              <p className="mt-2 text-muted-foreground">
                Upload a PDF and ask your first question in under a minute.
              </p>
            </div>
            <Link
              className="inline-flex items-center gap-2 rounded-md bg-foreground px-5 py-3 font-medium text-background transition-opacity hover:opacity-90"
              href="/chat"
              prefetch={false}
            >
              Open the app
              <ArrowRightIcon className="size-4" />
            </Link>
          </div>
        </section>
      </main>

      <footer className="border-border border-t">
        <div className="mx-auto max-w-6xl px-6 py-6 text-muted-foreground text-sm">
          Folio. Answers come only from the documents you upload.
        </div>
      </footer>
    </div>
  );
}

function ExampleChat() {
  return (
    <figure
      aria-label="Example conversation"
      className="rounded-2xl border border-border bg-card p-5 shadow-sm"
    >
      <div className="flex items-center gap-2 rounded-lg border border-border px-3 py-2 text-sm">
        <FileTextIcon className="size-4 text-muted-foreground" />
        team-handbook.pdf
        <span className="ml-auto text-muted-foreground text-xs">
          2 pages · ready
        </span>
      </div>
      <div className="mt-5 flex justify-end">
        <p className="max-w-[80%] rounded-2xl bg-muted px-4 py-2.5 text-sm">
          How many days a week can I work remotely?
        </p>
      </div>
      <div className="mt-4 text-sm leading-relaxed">
        You can work remotely up to <strong>3 days per week</strong>.{" "}
        <span className="rounded-md border border-border px-1.5 py-0.5 text-muted-foreground text-xs">
          team-handbook.pdf · p. 2
        </span>
      </div>
      <div className="mt-5 flex justify-end">
        <p className="max-w-[80%] rounded-2xl bg-muted px-4 py-2.5 text-sm">
          What's the parking policy?
        </p>
      </div>
      <p className="mt-4 text-muted-foreground text-sm">
        I don&apos;t know. The uploaded documents don&apos;t cover parking.
      </p>
    </figure>
  );
}

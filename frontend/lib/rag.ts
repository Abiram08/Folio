import "server-only";
import { ipAddress } from "@vercel/functions";
import type { RagCitation } from "@/lib/types";

/**
 * Server-side client for the RAG API. The browser never talks to the API directly:
 * every call goes through Next.js, which adds the internal key and the signed-in user's id.
 */
const RAG_API_URL = process.env.RAG_API_URL ?? "http://127.0.0.1:8000";
const RAG_INTERNAL_KEY = process.env.RAG_INTERNAL_KEY ?? "dev-internal-key";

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

export type RagStreamEvent =
  | { type: "status"; node: string; text: string }
  | {
      type: "sources";
      passages: { doc_id: string; filename: string; page: number }[];
    }
  | { type: "text"; delta: string }
  | { type: "error"; message: string }
  | {
      type: "done";
      result: {
        answer: string;
        citations: RagCitation[];
        refused: boolean;
        rewrites: number;
        seconds: number;
        key_source: "own" | "server" | "none";
        mode?: "search";
        usage: {
          cost_usd: number;
          input_tokens: number;
          output_tokens: number;
        };
      };
    };

export function ragFetch(path: string, userId: string, init: RequestInit = {}) {
  const headers = new Headers(init.headers);
  headers.set("x-internal-key", RAG_INTERNAL_KEY);
  headers.set("x-user-id", userId);
  return fetch(`${RAG_API_URL}${path}`, {
    ...init,
    cache: "no-store",
    headers,
  });
}

/** Header the browser uses to send a visitor's own Anthropic key with one request. */
export const LLM_KEY_HEADER = "x-llm-key";

/**
 * Headers the API needs from the visitor's request: their IP, for per-IP rate limits, and their
 * own API key if they set one. The key is passed straight through and never stored or logged.
 */
export function visitorHeaders(request: Request, { withKey = false } = {}) {
  const headers: Record<string, string> = {};
  const ip =
    ipAddress(request) ??
    request.headers.get("x-forwarded-for")?.split(",")[0]?.trim();
  if (ip) {
    headers["x-client-ip"] = ip;
  }
  const key = withKey ? request.headers.get(LLM_KEY_HEADER)?.trim() : "";
  if (key) {
    headers[LLM_KEY_HEADER] = key;
  }
  return headers;
}

/** Reads the API's server-sent events one JSON object at a time. */
export async function* readRagStream(
  body: ReadableStream<Uint8Array>
): AsyncGenerator<RagStreamEvent> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    // biome-ignore lint/performance/noAwaitInLoops: a stream is read one chunk at a time
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    let sep = buffer.indexOf("\n\n");
    while (sep !== -1) {
      const raw = buffer.slice(0, sep);
      buffer = buffer.slice(sep + 2);
      const line = raw.split("\n").find((l) => l.startsWith("data: "));
      if (line) {
        yield JSON.parse(line.slice(6)) as RagStreamEvent;
      }
      sep = buffer.indexOf("\n\n");
    }
  }
}

/** Passes the API's status code and message through to the browser. */
export async function relay(res: Response) {
  const body = await res.text();
  return new Response(body, {
    headers: {
      "content-type": res.headers.get("content-type") ?? "application/json",
    },
    status: res.status,
  });
}

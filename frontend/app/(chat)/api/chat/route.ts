import { ipAddress } from "@vercel/functions";
import {
  createUIMessageStream,
  createUIMessageStreamResponse,
  generateId,
} from "ai";
import { checkBotId } from "botid/server";
import { after } from "next/server";
import { createResumableStreamContext } from "resumable-stream";
import { auth, type UserType } from "@/app/(auth)/auth";
import { entitlementsByUserType } from "@/lib/ai/entitlements";
import {
  createStreamId,
  deleteChatById,
  getChatById,
  getMessageCountByUserId,
  getMessagesByChatId,
  saveChat,
  saveMessages,
} from "@/lib/db/queries";
import { ChatbotError } from "@/lib/errors";
import { ragFetch, readRagStream, visitorHeaders } from "@/lib/rag";
import { checkIpRateLimit } from "@/lib/ratelimit";
import type { ChatMessage } from "@/lib/types";
import {
  convertToUIMessages,
  generateUUID,
  getTextFromMessage,
} from "@/lib/utils";
import { type PostRequestBody, postRequestBodySchema } from "./schema";

export const maxDuration = 60;

function getStreamContext() {
  try {
    return createResumableStreamContext({ waitUntil: after });
  } catch {
    return null;
  }
}

export { getStreamContext };

/** Plain-text history for the RAG API's follow-up rewriting. */
function toHistory(messages: ChatMessage[]) {
  return messages
    .filter((m) => m.role === "user" || m.role === "assistant")
    .map((m) => ({ content: getTextFromMessage(m), role: m.role }))
    .filter((m) => m.content.trim().length > 0)
    .slice(-10);
}

export async function POST(request: Request) {
  let requestBody: PostRequestBody;

  try {
    requestBody = postRequestBodySchema.parse(await request.json());
  } catch {
    return new ChatbotError("bad_request:api").toResponse();
  }

  try {
    const { id, message, selectedVisibilityType } = requestBody;

    const [botIdResult, session] = await Promise.all([
      checkBotId().catch(() => null),
      auth(),
    ]);

    if (botIdResult?.isBot) {
      return new ChatbotError("forbidden:api").toResponse();
    }
    if (!session?.user) {
      return new ChatbotError("unauthorized:chat").toResponse();
    }
    if (message?.role !== "user") {
      return new ChatbotError("bad_request:api").toResponse();
    }

    await checkIpRateLimit(ipAddress(request));

    const userType: UserType = session.user.type;
    const messageCount = await getMessageCountByUserId({
      differenceInHours: 1,
      id: session.user.id,
    });
    if (messageCount > entitlementsByUserType[userType].maxMessagesPerHour) {
      return new ChatbotError("rate_limit:chat").toResponse();
    }

    const chat = await getChatById({ id });
    let previous: ChatMessage[] = [];
    let title: string | null = null;

    if (chat) {
      if (chat.userId !== session.user.id) {
        return new ChatbotError("forbidden:chat").toResponse();
      }
      previous = convertToUIMessages(await getMessagesByChatId({ id }));
    } else {
      title =
        getTextFromMessage(message as ChatMessage)
          .slice(0, 60)
          .trim() || "New chat";
      await saveChat({
        id,
        title,
        userId: session.user.id,
        visibility: selectedVisibilityType,
      });
    }

    await saveMessages({
      messages: [
        {
          attachments: [],
          chatId: id,
          createdAt: new Date(),
          id: message.id,
          parts: message.parts,
          role: "user",
        },
      ],
    });

    const question = getTextFromMessage(message as ChatMessage);
    const userId = session.user.id;

    const stream = createUIMessageStream<ChatMessage>({
      execute: async ({ writer }) => {
        writer.write({ type: "start" });
        writer.write({ type: "start-step" });
        writer.write({
          data: {
            message: "Searching your PDFs...",
            modelId: "rag",
            modelName: "RAG",
            phase: "waiting",
          },
          transient: true,
          type: "data-waiting-status",
        });
        if (title) {
          writer.write({ data: title, type: "data-chat-title" });
        }

        const res = await ragFetch("/v1/chat/stream", userId, {
          body: JSON.stringify({ history: toHistory(previous), question }),
          headers: {
            "content-type": "application/json",
            ...visitorHeaders(request, { withKey: true }),
          },
          method: "POST",
        });

        const textId = generateId();
        if (!res.ok || !res.body) {
          let detail =
            "The answer service is unavailable. Please try again in a moment.";
          try {
            detail = (await res.json()).detail ?? detail;
          } catch {
            /* keep the default */
          }
          writer.write({ id: textId, type: "text-start" });
          writer.write({ delta: detail, id: textId, type: "text-delta" });
          writer.write({ id: textId, type: "text-end" });
          writer.write({ type: "finish-step" });
          writer.write({ type: "finish" });
          return;
        }

        // Retrieval steps stream as a collapsible "reasoning" block; the answer streams as text.
        const reasoningId = generateId();
        let reasoningOpen = false;
        let textOpen = false;

        for await (const ev of readRagStream(res.body)) {
          if (ev.type === "status") {
            if (textOpen) {
              continue; // the answer has started; later status lines stay in the API's trace
            }
            if (!reasoningOpen) {
              writer.write({ id: reasoningId, type: "reasoning-start" });
              reasoningOpen = true;
            }
            writer.write({
              delta: `- ${ev.text}\n`,
              id: reasoningId,
              type: "reasoning-delta",
            });
          } else if (ev.type === "text") {
            if (reasoningOpen) {
              writer.write({ id: reasoningId, type: "reasoning-end" });
              reasoningOpen = false;
            }
            if (!textOpen) {
              writer.write({ id: textId, type: "text-start" });
              textOpen = true;
            }
            writer.write({ delta: ev.delta, id: textId, type: "text-delta" });
          } else if (ev.type === "done") {
            if (ev.result.citations.length > 0) {
              writer.write({
                data: ev.result.citations,
                type: "data-rag-citations",
              });
            }
            writer.write({
              data: {
                costUsd: ev.result.usage.cost_usd,
                keySource: ev.result.key_source,
                refused: ev.result.refused,
                rewrites: ev.result.rewrites,
                searchOnly: ev.result.mode === "search",
                seconds: ev.result.seconds,
                tokens:
                  ev.result.usage.input_tokens + ev.result.usage.output_tokens,
              },
              type: "data-rag-meta",
            });
          } else if (ev.type === "error") {
            if (!textOpen) {
              writer.write({ id: textId, type: "text-start" });
              textOpen = true;
            }
            writer.write({ delta: ev.message, id: textId, type: "text-delta" });
          }
        }
        if (reasoningOpen) {
          writer.write({ id: reasoningId, type: "reasoning-end" });
        }
        if (textOpen) {
          writer.write({ id: textId, type: "text-end" });
        }
        writer.write({ type: "finish-step" });
        writer.write({ type: "finish" });
      },
      generateId: generateUUID,
      onEnd: async ({ messages: finished }) => {
        if (finished.length > 0) {
          await saveMessages({
            messages: finished.map((m) => ({
              attachments: [],
              chatId: id,
              createdAt: new Date(),
              id: m.id,
              parts: m.parts,
              role: m.role,
            })),
          });
        }
      },
      onError: () => "Something went wrong while answering. Please try again.",
    });

    return createUIMessageStreamResponse({
      async consumeSseStream({ stream: sseStream }) {
        if (!process.env.REDIS_URL) {
          return;
        }
        try {
          const streamContext = getStreamContext();
          if (streamContext) {
            const streamId = generateId();
            await createStreamId({ chatId: id, streamId });
            await streamContext.createNewResumableStream(
              streamId,
              () => sseStream
            );
          }
        } catch {
          /* non-critical */
        }
      },
      stream,
    });
  } catch (error) {
    if (error instanceof ChatbotError) {
      return error.toResponse();
    }
    console.error("Unhandled error in chat API:", error, {
      vercelId: request.headers.get("x-vercel-id"),
    });
    return new ChatbotError("offline:chat").toResponse();
  }
}

export async function DELETE(request: Request) {
  const { searchParams } = new URL(request.url);
  const id = searchParams.get("id");

  if (!id) {
    return new ChatbotError("bad_request:api").toResponse();
  }

  const session = await auth();
  if (!session?.user) {
    return new ChatbotError("unauthorized:chat").toResponse();
  }

  const chat = await getChatById({ id });
  if (chat?.userId !== session.user.id) {
    return new ChatbotError("forbidden:chat").toResponse();
  }

  return Response.json(await deleteChatById({ id }), { status: 200 });
}

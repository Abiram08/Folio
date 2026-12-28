/**
 * The chat model is chosen on the RAG API (CHAT_MODEL there), not in the browser.
 * This list only feeds the model badge in the message box.
 */
export const DEFAULT_CHAT_MODEL = "anthropic/claude-haiku-5-5";

export const titleModel = {
  description: "Titles are the first words of the question; no model call",
  id: DEFAULT_CHAT_MODEL,
  name: "Claude Haiku 5.5",
  provider: "anthropic",
};

export type ModelCapabilities = {
  tools: boolean;
  vision: boolean;
  reasoning: boolean;
};

export type ChatModel = {
  id: string;
  name: string;
  provider: string;
  description: string;
  gatewayOrder?: string[];
  reasoningEffort?: "none" | "minimal" | "low" | "medium" | "high";
};

export const chatModels: ChatModel[] = [
  {
    description:
      "Hybrid search, reranking and page-cited answers from your PDFs",
    id: DEFAULT_CHAT_MODEL,
    name: "Claude Haiku 5.5 · PDF RAG",
    provider: "anthropic",
  },
];

const CAPABILITIES: Record<string, ModelCapabilities> = {
  [DEFAULT_CHAT_MODEL]: { reasoning: true, tools: false, vision: true },
};

export function getCapabilities(): Promise<Record<string, ModelCapabilities>> {
  return Promise.resolve(CAPABILITIES);
}

export const isDemo = false;

export type GatewayModelWithCapabilities = ChatModel & {
  capabilities: ModelCapabilities;
};

export function getAllGatewayModels(): Promise<GatewayModelWithCapabilities[]> {
  return Promise.resolve([]);
}

export function getActiveModels(): ChatModel[] {
  return chatModels;
}

export const allowedModelIds = new Set(chatModels.map((m) => m.id));

export const modelsByProvider = chatModels.reduce(
  (acc, model) => {
    acc[model.provider] = [...(acc[model.provider] ?? []), model];
    return acc;
  },
  {} as Record<string, ChatModel[]>
);

export type ModelAvailability = "healthy" | "impacted" | "unknown";

export function getModelAvailability(
  _modelId: string
): Promise<ModelAvailability> {
  return Promise.resolve("unknown");
}

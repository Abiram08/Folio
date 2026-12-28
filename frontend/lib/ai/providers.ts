import { gateway } from "ai";
import { titleModel } from "./models";

// Used only by the template's document tools, which this app doesn't enable.
// Chat answers come from the RAG API (see app/(chat)/api/chat/route.ts).
export function getLanguageModel(modelId: string) {
  return gateway.languageModel(modelId);
}

export function getTitleModel() {
  return gateway.languageModel(titleModel.id);
}

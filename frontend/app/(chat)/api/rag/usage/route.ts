import { auth } from "@/app/(auth)/auth";
import { ragFetch, relay } from "@/lib/rag";

/** What this account has spent on its own API key, and whether the server has a key. */
export async function GET() {
  const session = await auth();
  if (!session?.user) {
    return Response.json({ detail: "Unauthorized" }, { status: 401 });
  }
  return relay(await ragFetch("/v1/usage", session.user.id));
}

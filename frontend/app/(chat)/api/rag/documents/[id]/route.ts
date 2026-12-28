import { auth } from "@/app/(auth)/auth";
import { ragFetch, relay } from "@/lib/rag";

export async function DELETE(
  _request: Request,
  { params }: { params: Promise<{ id: string }> }
) {
  const session = await auth();
  if (!session?.user) {
    return Response.json({ detail: "Unauthorized" }, { status: 401 });
  }
  const { id } = await params;
  return relay(
    await ragFetch(`/v1/documents/${encodeURIComponent(id)}`, session.user.id, {
      method: "DELETE",
    })
  );
}

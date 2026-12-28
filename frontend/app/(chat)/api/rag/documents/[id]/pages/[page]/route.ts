import { auth } from "@/app/(auth)/auth";
import { ragFetch } from "@/lib/rag";

export async function GET(
  _request: Request,
  { params }: { params: Promise<{ id: string; page: string }> }
) {
  const session = await auth();
  if (!session?.user) {
    return new Response("Unauthorized", { status: 401 });
  }
  const { id, page } = await params;
  if (!/^\d+$/.test(page)) {
    return new Response("Bad page", { status: 400 });
  }
  const res = await ragFetch(
    `/v1/documents/${encodeURIComponent(id)}/pages/${page}`,
    session.user.id
  );
  if (!res.ok) {
    return new Response("Not found", { status: res.status });
  }
  return new Response(res.body, {
    headers: {
      "cache-control": "private, max-age=86400",
      "content-type": "image/png",
    },
  });
}

import { auth } from "@/app/(auth)/auth";
import { ragFetch, relay, visitorHeaders } from "@/lib/rag";

const MAX_UPLOAD_BYTES = 4 * 1024 * 1024;

export async function GET() {
  const session = await auth();
  if (!session?.user) {
    return Response.json({ detail: "Unauthorized" }, { status: 401 });
  }
  return relay(await ragFetch("/v1/documents", session.user.id));
}

export async function POST(request: Request) {
  const session = await auth();
  if (!session?.user) {
    return Response.json({ detail: "Unauthorized" }, { status: 401 });
  }
  const form = await request.formData();
  const file = form.get("file");
  if (!(file instanceof File)) {
    return Response.json({ detail: "No file uploaded." }, { status: 400 });
  }
  // Vercel functions accept request bodies up to ~4.5 MB.
  if (file.size > MAX_UPLOAD_BYTES) {
    return Response.json(
      { detail: "The file is larger than 4 MB, the limit for this demo." },
      { status: 413 }
    );
  }
  const upstream = new FormData();
  upstream.append("file", file, file.name);
  return relay(
    await ragFetch("/v1/documents", session.user.id, {
      body: upstream,
      headers: visitorHeaders(request),
      method: "POST",
    })
  );
}

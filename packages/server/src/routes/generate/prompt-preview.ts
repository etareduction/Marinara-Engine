import type { FastifyInstance, FastifyRequest } from "fastify";
import { PROXY_FORWARDING_HEADERS } from "../../middleware/ip-allowlist.js";

type PromptPreviewBody = {
  prompt?: { messages: Array<{ role: string; content: string }>; advancedMemory?: unknown };
  parameters?: Record<string, unknown>;
  error?: string;
};

/**
 * Call POST /api/generate/dryRun (or its abort) from inside another route, as the same visitor. The outer route has already passed
 * CSRF and access checks; the hop keeps the visitor's own session headers and drops the ones that describe a proxied
 * remote request.
 */
export async function forwardDryRun(
  app: FastifyInstance,
  request: FastifyRequest,
  payload: Record<string, unknown>,
  url: "/api/generate/dryRun" | "/api/generate/dryRun/abort" = "/api/generate/dryRun",
) {
  const headers: Record<string, string | string[] | undefined> = {
    ...request.headers,
    "content-type": "application/json",
  };
  delete headers["content-length"];
  delete headers["transfer-encoding"];
  // The internal hop is a local call, not a proxied visitor, and the outer route already passed CSRF.
  for (const header of PROXY_FORWARDING_HEADERS) delete headers[header];
  delete headers.host;
  delete headers[":authority"];
  delete headers.origin;
  delete headers.referer;
  delete headers["sec-fetch-site"];
  return app.inject({
    method: "POST",
    url,
    // The outer route already authorized this read. A synthetic remote socket cannot reproduce Tailscale's local interface.
    remoteAddress: "127.0.0.1",
    headers,
    payload,
  });
}

/** Reuse the read-only generation assembly for preview entry points, including its audience and budget checks. */
export async function forwardPromptPreview(
  app: FastifyInstance,
  request: FastifyRequest,
  payload: Record<string, unknown>,
): Promise<{ statusCode: number; body: PromptPreviewBody }> {
  const response = await forwardDryRun(app, request, {
    ...payload,
    returnPrompt: true,
    streaming: false,
    wrapLastMessage: true,
    injectLorebook: true,
    injectTrackers: true,
    injectChatSummary: true,
  });
  try {
    return {
      statusCode: response.statusCode,
      body: response.json<PromptPreviewBody>(),
    };
  } catch {
    return {
      statusCode: response.statusCode >= 400 ? response.statusCode : 502,
      body: { error: "Prompt preview could not be prepared." },
    };
  }
}

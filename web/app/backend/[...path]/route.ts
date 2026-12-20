import type { NextRequest } from 'next/server';

const ADAPTER_URL = (
  process.env.ADAPTER_URL ?? 'http://127.0.0.1:3000'
).replace(/\/+$/, '');
const ADAPTER_API_KEY = process.env.ADAPTER_API_KEY;

export const dynamic = 'force-dynamic';

interface RouteContext {
  params: Promise<{ path: string[] }>;
}

async function proxy(request: NextRequest, context: RouteContext) {
  const { path } = await context.params;
  const target = new URL(`${ADAPTER_URL}/${path.join('/')}`);
  target.search = request.nextUrl.search;

  const headers = new Headers();
  const contentType = request.headers.get('content-type');
  if (contentType) {
    headers.set('content-type', contentType);
  }
  if (ADAPTER_API_KEY) {
    headers.set('x-api-key', ADAPTER_API_KEY);
  }

  const init: RequestInit = {
    method: request.method,
    headers,
    cache: 'no-store',
  };

  if (request.method !== 'GET' && request.method !== 'HEAD') {
    init.body = await request.text();
  }

  try {
    const response = await fetch(target, init);
    const responseHeaders = new Headers();
    const responseType = response.headers.get('content-type');
    if (responseType) {
      responseHeaders.set('content-type', responseType);
    }

    return new Response(response.body, {
      status: response.status,
      headers: responseHeaders,
    });
  } catch (error) {
    return Response.json(
      {
        error: 'Adapter unreachable',
        detail: error instanceof Error ? error.message : String(error),
      },
      { status: 502 },
    );
  }
}

export const GET = proxy;
export const POST = proxy;

import http from 'node:http';
import https from 'node:https';
import { Readable } from 'node:stream';
import { NextRequest } from 'next/server';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

const BACKEND_URL = (
  process.env.BACKEND_API_URL ||
  process.env.NEXT_PUBLIC_API_URL ||
  'http://127.0.0.1:8000'
).replace(/\/$/, '');

async function proxy(
  req: NextRequest,
  context: { params: { path: string[] } }
): Promise<Response> {
  const path = context.params.path.join('/');
  const search = req.nextUrl.search || '';
  const targetUrl = new URL(`/api/${path}${search}`, BACKEND_URL);
  const client = targetUrl.protocol === 'https:' ? https : http;

  const headers: Record<string, string> = {
    'ngrok-skip-browser-warning': 'true',
  };
  const contentType = req.headers.get('content-type');
  if (contentType) headers['content-type'] = contentType;
  const contentLength = req.headers.get('content-length');
  if (contentLength) headers['content-length'] = contentLength;

  return new Promise<Response>((resolve) => {
    const proxyReq = client.request(
      targetUrl,
      {
        method: req.method,
        headers,
        family: 4,
      },
      (proxyRes) => {
        const resHeaders = new Headers();
        for (const key of ['content-type', 'content-disposition', 'content-length']) {
          const val = proxyRes.headers[key];
          if (typeof val === 'string') resHeaders.set(key, val);
        }
        const status = proxyRes.statusCode || 502;
        if (req.method === 'HEAD' || status === 204 || status === 304) {
          proxyRes.resume();
          resolve(new Response(null, { status, headers: resHeaders }));
          return;
        }
        const webStream = Readable.toWeb(proxyRes) as unknown as ReadableStream;
        resolve(new Response(webStream, { status, headers: resHeaders }));
      }
    );

    proxyReq.on('error', (err) => {
      resolve(Response.json({ detail: err.message }, { status: 502 }));
    });

    if (req.method !== 'GET' && req.method !== 'HEAD' && req.body) {
      const nodeBody = Readable.fromWeb(req.body as unknown as import('node:stream/web').ReadableStream);
      nodeBody.on('error', (err) => proxyReq.destroy(err));
      nodeBody.pipe(proxyReq);
    } else {
      proxyReq.end();
    }
  });
}

export const GET = proxy;
export const POST = proxy;
export const PUT = proxy;
export const DELETE = proxy;
export const PATCH = proxy;

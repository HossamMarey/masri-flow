// Optional text-enhancement gateway for Masri Flow, built on the Vercel AI SDK.
// Used only for non-Gemini providers (Gemini is called directly from Python).
// Thin and stateless: Python sends provider/model/credentials + the prompt per request,
// this process only translates that into one `generateText` call. Binds to 127.0.0.1 on a
// random port and prints `{"port":N}` on stdout so the parent process can find it.

import { createServer } from 'node:http';
import { generateText } from 'ai';
import { createAnthropic } from '@ai-sdk/anthropic';
import { createGoogleGenerativeAI } from '@ai-sdk/google';
import { createOpenAI } from '@ai-sdk/openai';
import { createGroq } from '@ai-sdk/groq';
import { createOpenAICompatible } from '@ai-sdk/openai-compatible';

const TOKEN = process.env.MASRI_SIDECAR_TOKEN ?? '';
const MAX_BODY_BYTES = 1024 * 1024;

function resolveModel({ provider, model, apiKey, baseURL }) {
  const key = apiKey || undefined; // undefined -> SDK falls back to its provider env var
  switch (provider) {
    case 'anthropic':
      return createAnthropic({ apiKey: key })(model);
    case 'google':
      return createGoogleGenerativeAI({ apiKey: key })(model);
    case 'openai':
      return createOpenAI({ apiKey: key }).chat(model);
    case 'groq':
      return createGroq({ apiKey: key })(model);
    case 'openai-compatible': {
      if (!baseURL) throw new Error('openai-compatible provider needs a baseURL');
      return createOpenAICompatible({ name: 'custom', baseURL, apiKey: key })(model);
    }
    default:
      throw new Error(`Unknown provider: ${provider}`);
  }
}

function readJson(req) {
  return new Promise((resolve, reject) => {
    let size = 0;
    const parts = [];
    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > MAX_BODY_BYTES) {
        reject(new Error('request body too large'));
        req.destroy();
        return;
      }
      parts.push(chunk);
    });
    req.on('end', () => {
      try {
        resolve(JSON.parse(Buffer.concat(parts).toString('utf8')));
      } catch (err) {
        reject(err);
      }
    });
    req.on('error', reject);
  });
}

function send(res, status, body) {
  const data = JSON.stringify(body);
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': Buffer.byteLength(data),
  });
  res.end(data);
}

const server = createServer(async (req, res) => {
  if (TOKEN && req.headers['x-masri-token'] !== TOKEN) {
    return send(res, 401, { error: 'unauthorized' });
  }

  if (req.method === 'GET' && req.url === '/health') {
    return send(res, 200, { ok: true });
  }

  if (req.method === 'POST' && req.url === '/generate') {
    const startedAt = Date.now();
    try {
      const body = await readJson(req);
      const timeoutMs = Number(body.timeoutMs) > 0 ? Number(body.timeoutMs) : 8000;
      const { text, usage } = await generateText({
        model: resolveModel(body),
        system: body.system,
        prompt: body.prompt,
        temperature: body.temperature ?? 0,
        maxOutputTokens: body.maxOutputTokens ?? 1024,
        abortSignal: AbortSignal.timeout(timeoutMs),
      });
      return send(res, 200, { text, usage, ms: Date.now() - startedAt });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      return send(res, 502, { error: message, ms: Date.now() - startedAt });
    }
  }

  send(res, 404, { error: 'not found' });
});

server.listen(0, '127.0.0.1', () => {
  const { port } = server.address();
  process.stdout.write(JSON.stringify({ port }) + '\n');
});

// Exit when the parent Python process goes away (stdin closes).
process.stdin.resume();
process.stdin.on('end', () => process.exit(0));
process.stdin.on('close', () => process.exit(0));

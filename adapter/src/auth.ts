import type { FastifyInstance } from 'fastify';

export function registerApiKeyAuth(
  app: FastifyInstance,
  apiKey: string | undefined,
): void {
  if (!apiKey) {
    return;
  }

  app.addHook('onRequest', async (request, reply) => {
    const path = request.url.split('?')[0];
    if (path === '/health' || path === '/') {
      return;
    }

    const authorization = request.headers.authorization;
    const bearer = authorization?.startsWith('Bearer ')
      ? authorization.slice('Bearer '.length)
      : undefined;
    const headerKey = request.headers['x-api-key'];
    const apiKeyHeader = Array.isArray(headerKey) ? headerKey[0] : headerKey;
    const provided = bearer ?? apiKeyHeader;

    if (provided !== apiKey) {
      return reply.code(401).send({ error: 'Unauthorized' });
    }
  });
}

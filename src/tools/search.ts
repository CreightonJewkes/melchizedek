/**
 * Progressive retrieval tools: m9k_search, m9k_context, m9k_full.
 */

import { z } from 'zod';
import type { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js';
import { search } from '../search.js';
import { DateInputError, dateErrorResult, resolveDateRange } from '../dates.js';
import { SOURCE_PARAM, type ToolContext } from './context.js';

export function registerSearchTools(server: McpServer, ctx: ToolContext): void {
  server.registerTool(
    'm9k_search',
    {
      description:
        'Search indexed past conversations. Returns compact results with snippets. Ranked by relevance alone unless a project or session boost is configured. Use m9k_context or m9k_full to drill down.',
      inputSchema: {
        query: z.string().describe('Search query (keywords or natural language)'),
        project: z
          .string()
          .optional()
          .describe('Filter by project path. Omit for cross-project search.'),
        limit: z.number().int().min(1).max(50).default(10).describe('Max results'),
        since: z
          .string()
          .optional()
          .describe(
            "Only results from this date on: ISO-8601 (local time unless it has an offset) or relative ('yesterday', '3 days ago').",
          ),
        until: z
          .string()
          .optional()
          .describe('Only results before this date (exclusive). Same formats as since.'),
        timeframe: z
          .string()
          .optional()
          .describe(
            "Named date range in local time, e.g. 'today', 'yesterday', 'last week', 'this month', 'past 3 days', '2 hours ago' (one hour either side). since/until override its sides.",
          ),
        order: z
          .enum(['score', 'date_asc', 'date_desc'])
          .default('score')
          .describe(
            'Sort order: score (relevance), date_asc (oldest first), date_desc (newest first)',
          ),
        source: SOURCE_PARAM,
      },
      annotations: {
        readOnlyHint: true,
        destructiveHint: false,
        idempotentHint: true,
        openWorldHint: false,
      },
    },
    async ({ query, project, limit, since, until, timeframe, order }) => {
      let range;
      try {
        range = resolveDateRange({ since, until, timeframe }, ctx.clock?.() ?? new Date());
      } catch (err) {
        if (err instanceof DateInputError) return dateErrorResult(err);
        throw err;
      }
      const results = await search(
        ctx.db,
        {
          query,
          project,
          currentProject: ctx.currentProject,
          currentSession: ctx.currentSession,
          projectBoost: ctx.cfg.projectBoost,
          sessionBoost: ctx.cfg.sessionBoost,
          candidateDepth: ctx.cfg.candidateDepth,
          limit,
          since: range.since,
          until: range.until,
          order,
        },
        ctx.searchContext,
      );
      return {
        content: [{ type: 'text' as const, text: JSON.stringify(results) }],
      };
    },
  );

  server.registerTool(
    'm9k_context',
    {
      description:
        'Get a chunk with surrounding context (adjacent chunks in the same session). Use after m9k_search to understand the conversation flow.',
      inputSchema: {
        chunkId: z.string().describe('The chunk ID to get context for'),
        window: z
          .number()
          .int()
          .min(1)
          .max(10)
          .default(3)
          .describe('Number of chunks before/after to include'),
        budgetChars: z
          .number()
          .int()
          .min(1000)
          .optional()
          .describe(
            'Optional reply size budget in characters: the target and its nearest neighbours, whole, while they fit; the rest are listed in omitted. Stored text is never cut.',
          ),
      },
      annotations: {
        readOnlyHint: true,
        destructiveHint: false,
        idempotentHint: true,
        openWorldHint: false,
      },
    },
    async ({ chunkId, window, budgetChars }) => {
      const target = ctx.db
        .prepare('SELECT session_id, idx FROM conv_chunks WHERE id = ? AND deleted_at IS NULL')
        .get(chunkId) as { session_id: string; idx: number } | undefined;

      if (!target) {
        return {
          content: [
            {
              type: 'text' as const,
              text: JSON.stringify({ error: 'Chunk not found', chunkId }),
            },
          ],
          isError: true,
        };
      }

      const minIdx = Math.max(0, target.idx - window);
      const maxIdx = target.idx + window;

      const rows = ctx.db
        .prepare(
          `SELECT id, session_id, idx, kind, user_content, assistant_content, hash, timestamp, token_count, tags, metadata_json
           FROM conv_chunks WHERE session_id = ? AND idx BETWEEN ? AND ? AND deleted_at IS NULL ORDER BY idx`,
        )
        .all(target.session_id, minIdx, maxIdx) as Array<{ id: string; idx: number }>;

      if (budgetChars === undefined) {
        return {
          content: [
            {
              type: 'text' as const,
              text: JSON.stringify({ target: chunkId, chunks: rows }),
            },
          ],
        };
      }
      // Nearest first (the target is at distance 0), whole chunks only, until one does not fit.
      const kept = new Set<string>();
      let used = 0;
      for (const r of [...rows].sort(
        (a, b) => Math.abs(a.idx - target.idx) - Math.abs(b.idx - target.idx),
      )) {
        const size = JSON.stringify(r).length;
        if (kept.size > 0 && used + size > budgetChars) break;
        kept.add(r.id);
        used += size;
      }
      return {
        content: [
          {
            type: 'text' as const,
            text: JSON.stringify({
              target: chunkId,
              chunks: rows.filter((r) => kept.has(r.id)),
              omitted: rows.filter((r) => !kept.has(r.id)).map((r) => r.id),
            }),
          },
        ],
      };
    },
  );

  server.registerTool(
    'm9k_full',
    {
      description:
        'Retrieve full content of chunks by IDs. Use after m9k_search to get complete context.',
      inputSchema: {
        chunkIds: z.array(z.string()).min(1).max(20).describe('Chunk IDs to retrieve in full'),
        budgetChars: z
          .number()
          .int()
          .min(1000)
          .optional()
          .describe(
            'Optional reply size budget in characters. Whole chunks in the given order while they fit (at least one); the reply is then { chunks, missing, next }, and next can be passed to a second call. Stored text is never cut.',
          ),
      },
      annotations: {
        readOnlyHint: true,
        destructiveHint: false,
        idempotentHint: true,
        openWorldHint: false,
      },
    },
    async ({ chunkIds, budgetChars }) => {
      const ids = [...new Set(chunkIds)];
      const placeholders = ids.map(() => '?').join(',');
      const stmt = ctx.db.prepare(
        `SELECT id, session_id, idx, kind, user_content, assistant_content, hash, timestamp, token_count, tags, metadata_json
         FROM conv_chunks WHERE id IN (${placeholders}) AND deleted_at IS NULL`,
      );
      const byId = new Map((stmt.all(...ids) as Array<{ id: string }>).map((r) => [r.id, r]));
      // In the order asked for (SQL IN returns rowid order), each id once.
      const ordered = ids.flatMap((id) => (byId.has(id) ? [byId.get(id)!] : []));
      if (budgetChars === undefined) {
        return { content: [{ type: 'text' as const, text: JSON.stringify(ordered) }] };
      }
      const chunks: typeof ordered = [];
      let used = 0;
      for (const r of ordered) {
        const size = JSON.stringify(r).length;
        if (chunks.length > 0 && used + size > budgetChars) break;
        chunks.push(r);
        used += size;
      }
      return {
        content: [
          {
            type: 'text' as const,
            text: JSON.stringify({
              chunks,
              missing: ids.filter((id) => !byId.has(id)),
              next: ordered.slice(chunks.length).map((r) => r.id),
            }),
          },
        ],
      };
    },
  );
}

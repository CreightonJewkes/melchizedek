import { describe, it, expect, beforeAll, afterAll } from 'vitest';
import type Database from 'better-sqlite3';
import { openMemoryDatabase, insertVectorsBatch } from '../src/db.js';
import { searchVectorized } from '../src/search.js';

/**
 * A search with a date or project filter must stay exact (the scope is applied before the
 * cut) at a cost that follows the size of the scope. It used to compute the distance to
 * every vector in the corpus and join each one to its chunk and session, which made the
 * filtered vector stage tens of times slower than the unfiltered one.
 */
const N = 6000;
const RECENT = 20;
const DIMS = 384;

// Deterministic pseudo-random unit vectors (mulberry32).
function rng(seed: number): () => number {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function unitVector(next: () => number): Float32Array {
  const v = new Float32Array(DIMS);
  let norm = 0;
  for (let i = 0; i < DIMS; i++) {
    v[i] = next() * 2 - 1;
    norm += v[i] * v[i];
  }
  norm = Math.sqrt(norm);
  for (let i = 0; i < DIMS; i++) v[i] /= norm;
  return v;
}
const l2 = (a: Float32Array, b: Float32Array) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return Math.sqrt(s);
};
const median = (v: number[]) => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)];

describe('filtered vector search: exact, at the cost of its scope', () => {
  let db: Database.Database;
  const vectors = new Map<string, Float32Array>();
  const timestamps = new Map<string, string>();
  const next = rng(42);
  const query = unitVector(rng(7));

  beforeAll(() => {
    db = openMemoryDatabase().db;
    db.prepare(
      `INSERT INTO conv_sessions (id, project, jsonl_path, started_at) VALUES
       ('old', '/old', '/t/old', '2026-01-01'), ('recent', '/recent', '/t/recent', '2026-03-01')`,
    ).run();
    const ins = db.prepare(
      `INSERT INTO conv_chunks (id, session_id, idx, user_content, assistant_content, hash, timestamp)
       VALUES (?, ?, ?, 'question', 'answer', ?, ?)`,
    );
    const items: Array<{ chunkId: string; embedding: Float32Array }> = [];
    db.transaction(() => {
      for (let i = 0; i < N; i++) {
        const recent = i >= N - RECENT;
        const id = `${recent ? 'recent' : 'old'}:${i}`;
        const day = String((i % 28) + 1).padStart(2, '0');
        const ts = recent ? `2026-03-${day}T12:00:00.000Z` : `2026-01-${day}T12:00:00.000Z`;
        ins.run(id, recent ? 'recent' : 'old', i, `h${i}`, ts);
        const v = unitVector(next);
        vectors.set(id, v);
        timestamps.set(id, ts);
        items.push({ chunkId: id, embedding: v });
      }
    })();
    insertVectorsBatch(db, items);
  }, 60_000);
  afterAll(() => db.close());

  const bruteForce = (inScope: (id: string) => boolean, k: number) =>
    [...vectors]
      .filter(([id]) => inScope(id))
      .map(([id, v]) => ({ id, d: l2(query, v) }))
      .sort((a, b) => a.d - b.d)
      .slice(0, k)
      .map((r) => r.id);

  it('returns the true nearest chunks inside a narrow and a wide scope', () => {
    const narrow = searchVectorized(db, query, 10, 2, '_text', { project: '/recent' });
    expect(narrow.map((r) => r.chunkId)).toEqual(bruteForce((id) => id.startsWith('recent'), 10));

    const until = '2026-01-15T00:00:00.000Z';
    const wide = searchVectorized(db, query, 10, 2, '_text', { until });
    expect(wide.map((r) => r.chunkId)).toEqual(bruteForce((id) => timestamps.get(id)! < until, 10));
    expect(wide.every((r) => r.project === '/old' && r.snippet === 'question answer')).toBe(true);
  });

  it('a narrow scope costs about what an unfiltered search does, not a pass over the corpus', () => {
    const time = (fn: () => unknown) => {
      const runs: number[] = [];
      for (let i = 0; i < 7; i++) {
        const t0 = performance.now();
        fn();
        runs.push(performance.now() - t0);
      }
      return median(runs);
    };
    const unfiltered = time(() => searchVectorized(db, query, 20, 2));
    const scoped = time(() =>
      searchVectorized(db, query, 20, 2, '_text', { since: '2026-03-01T00:00:00.000Z' }),
    );
    // The old full pass was 20 to 50 times the unfiltered cost at this size.
    expect(scoped).toBeLessThan(Math.max(unfiltered * 5, 10));
  });
});

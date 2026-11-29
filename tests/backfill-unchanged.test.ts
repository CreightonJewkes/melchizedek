import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'fs';
import os from 'os';
import path from 'path';
import type Database from 'better-sqlite3';
import { backfillExistingSessions } from '../src/indexer.js';
import { closeDatabase, openMemoryDatabase } from '../src/db.js';

/**
 * The backfill runs at every daemon start, and hourly, over every transcript on disk. It
 * must cost a stat per unchanged file, not a read and a hash of it: transcripts are
 * append-only, so the size and modification time recorded at indexing say whether there is
 * anything new.
 */
const turn = (user: string, reply: string) =>
  [
    {
      type: 'user',
      sessionId: 's1',
      cwd: '/proj',
      timestamp: '2026-11-20T00:00:00.000Z',
      message: { role: 'user', content: user },
    },
    {
      type: 'assistant',
      sessionId: 's1',
      cwd: '/proj',
      timestamp: '2026-11-20T00:00:05.000Z',
      message: { role: 'assistant', content: [{ type: 'text', text: reply }] },
    },
  ]
    .map((l) => JSON.stringify(l))
    .join('\n');

describe('backfill of unchanged transcripts', () => {
  let db: Database.Database;
  let dir: string;
  let file: string;
  const MTIME = 1_700_000_000; // whole seconds, so it can be set again exactly
  beforeEach(() => {
    db = openMemoryDatabase().db;
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'm9k-backfill-'));
    fs.mkdirSync(path.join(dir, '-proj'));
    file = path.join(dir, '-proj', 's1.jsonl');
  });
  afterEach(() => closeDatabase(db));

  it('skips a file whose size and modification time are as indexed, and reads one that grew', () => {
    fs.writeFileSync(file, turn('aaaa', 'bbbb'));
    fs.utimesSync(file, MTIME, MTIME);
    expect(backfillExistingSessions(db, dir)).toMatchObject({ scanned: 1, indexed: 1 });

    // Same length, same modification time: only reading the file could tell it apart.
    fs.writeFileSync(file, turn('cccc', 'dddd'));
    fs.utimesSync(file, MTIME, MTIME);
    expect(backfillExistingSessions(db, dir)).toMatchObject({ scanned: 1, indexed: 0, skipped: 1 });

    // A transcript that grew is read and indexed.
    fs.appendFileSync(file, '\n' + turn('eeee', 'ffff'));
    expect(backfillExistingSessions(db, dir)).toMatchObject({ scanned: 1, indexed: 1 });
    expect((db.prepare('SELECT count(*) AS n FROM conv_chunks').get() as { n: number }).n).toBe(2);
  });
});

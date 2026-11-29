import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'fs';
import os from 'os';
import path from 'path';
import type Database from 'better-sqlite3';
import {
  backfillExistingSessions,
  chunkMessages,
  indexConvSession,
  INDEXER_VERSION,
  parseJSONL,
} from '../src/indexer.js';
import { closeDatabase, getMeta, openMemoryDatabase, setMeta } from '../src/db.js';

/**
 * A prompt typed while Claude is working is written to the transcript as a queued_command
 * attachment, not as a user line. It is the user's own words (often a correction or a
 * decision), so it must be indexed, as the start of its own exchange.
 */
const SID = '11111111-2222-3333-4444-555555555555';
const line = (o: Record<string, unknown>) => JSON.stringify({ sessionId: SID, cwd: '/proj', ...o });
const user = (text: string, ts: string) =>
  line({ type: 'user', uuid: `u-${ts}`, timestamp: ts, message: { role: 'user', content: text } });
const assistant = (text: string, ts: string) =>
  line({
    type: 'assistant',
    uuid: `a-${ts}`,
    timestamp: ts,
    message: { role: 'assistant', content: [{ type: 'text', text }] },
  });
const queued = (prompt: unknown, kind: string, ts: string) =>
  line({
    type: 'attachment',
    uuid: `q-${ts}`,
    timestamp: ts,
    attachment: {
      type: 'queued_command',
      prompt,
      commandMode: kind === 'task-notification' ? 'task-notification' : 'prompt',
      origin: { kind },
      timestamp: ts,
    },
  });

const TRANSCRIPT = [
  user('set up the nightly export job', '2026-11-20T03:30:00.000Z'),
  assistant('Starting on the export job.', '2026-11-20T03:30:05.000Z'),
  queued('also require my approval beyond three rounds', 'human', '2026-11-20T03:32:54.000Z'),
  assistant('Understood: approval is required after round three.', '2026-11-20T03:33:10.000Z'),
].join('\n');

describe('prompts typed while Claude is working', () => {
  it('are read as user messages and start their own exchange', () => {
    const chunks = chunkMessages(parseJSONL(TRANSCRIPT));
    expect(chunks).toHaveLength(2);
    expect(chunks[0].userContent).toBe('set up the nightly export job');
    expect(chunks[0].assistantContent).toBe('Starting on the export job.');
    expect(chunks[1].userContent).toBe('also require my approval beyond three rounds');
    expect(chunks[1].assistantContent).toBe('Understood: approval is required after round three.');
    expect(chunks[1].timestamp).toBe('2026-11-20T03:32:54.000Z');
  });

  it('take text blocks from a prompt that carries an image', () => {
    const t = [
      user('look at this folder', '2026-11-20T03:30:00.000Z'),
      queued(
        [{ type: 'image' }, { type: 'text', text: 'who made these files?' }],
        'human',
        '2026-11-20T03:31:00.000Z',
      ),
    ].join('\n');
    expect(chunkMessages(parseJSONL(t)).map((c) => c.userContent)).toEqual([
      'look at this folder',
      'who made these files?',
    ]);
  });

  it('leave machine-queued messages out: task notifications and other sessions', () => {
    const t = [
      user('run the build', '2026-11-20T03:30:00.000Z'),
      queued(
        '<task-notification>done</task-notification>',
        'task-notification',
        '2026-11-20T03:31:00.000Z',
      ),
      queued('report from another session', 'peer', '2026-11-20T03:32:00.000Z'),
      queued('   ', 'human', '2026-11-20T03:33:00.000Z'),
    ].join('\n');
    expect(parseJSONL(t)).toHaveLength(1);
  });
});

describe('transcripts indexed by an older indexer', () => {
  let db: Database.Database;
  let dir: string;
  beforeEach(() => {
    db = openMemoryDatabase().db;
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'm9k-queued-'));
    fs.mkdirSync(path.join(dir, '-proj'));
    fs.writeFileSync(path.join(dir, '-proj', `${SID}.jsonl`), TRANSCRIPT);
  });
  afterEach(() => closeDatabase(db));

  const chunkRows = () =>
    db.prepare('SELECT id, rowid, user_content FROM conv_chunks ORDER BY idx').all() as Array<{
      id: string;
      rowid: number;
      user_content: string;
    }>;

  it('are re-read once by the startup backfill, keeping unchanged exchanges', () => {
    // As an older indexer left it: the file recorded as indexed, the typed prompt missing.
    indexConvSession(db, SID, TRANSCRIPT, '/proj', path.join(dir, '-proj', `${SID}.jsonl`));
    db.prepare('DELETE FROM conv_chunks WHERE id = ?').run(`${SID}:1`);
    setMeta(db, 'indexer_version', '1');
    const before = chunkRows();
    expect(before).toHaveLength(1);

    expect(backfillExistingSessions(db, dir).indexed).toBe(1);
    const after = chunkRows();
    expect(after.map((c) => c.user_content)).toEqual([
      'set up the nightly export job',
      'also require my approval beyond three rounds',
    ]);
    expect(after[0].rowid).toBe(before[0].rowid); // the unchanged exchange kept its row (and vector)
    expect(getMeta(db, 'indexer_version')).toBe(String(INDEXER_VERSION));

    // Next start: nothing to do.
    expect(backfillExistingSessions(db, dir).indexed).toBe(0);
  });
});

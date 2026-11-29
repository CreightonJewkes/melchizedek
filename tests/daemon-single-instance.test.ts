import { describe, it, expect, afterEach } from 'vitest';
import { spawn, spawnSync, type ChildProcess } from 'child_process';
import fs from 'fs';
import net from 'net';
import os from 'os';
import path from 'path';
import { claimPidFile, releasePidFile, socketAnswers } from '../src/daemon-lock.js';

/**
 * Only one daemon may serve the socket, however many start at once (every session's proxy
 * spawns one when it finds no socket, and launchd starts its own), and a daemon that loses
 * must leave the winner's PID file and socket alone. The process tests run the built daemon,
 * so `npm run build` comes first; models are off so a start takes a moment, not seconds.
 */
const DIST = path.join(import.meta.dirname, '..', 'dist', 'daemon.js');

function tempHome(): {
  home: string;
  dir: string;
  pidFile: string;
  sock: string;
  env: NodeJS.ProcessEnv;
} {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), 'm9k-one-'));
  const dir = path.join(home, '.melchizedek');
  fs.mkdirSync(dir);
  const jsonl = path.join(home, 'projects');
  fs.mkdirSync(jsonl);
  return {
    home,
    dir,
    pidFile: path.join(dir, 'daemon.pid'),
    sock: path.join(dir, 'daemon.sock'),
    env: {
      ...process.env,
      HOME: home,
      USERPROFILE: home,
      M9K_EMBEDDINGS: 'false',
      M9K_RERANKER: 'false',
      M9K_JSONL_DIR: jsonl,
    },
  };
}

const alive = (pid: number): boolean => {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
};

async function waitFor(check: () => boolean | Promise<boolean>, ms = 15_000): Promise<boolean> {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    if (await check()) return true;
    await new Promise((r) => setTimeout(r, 50));
  }
  return false;
}

describe('PID file claim', () => {
  it('is exclusive: the second claimant gets the live holder back', () => {
    const { pidFile } = tempHome();
    expect(claimPidFile(pidFile, process.pid)).toBeNull();
    expect(fs.readFileSync(pidFile, 'utf8')).toBe(String(process.pid));
    // Another process asking finds this (live) one holding it.
    expect(claimPidFile(pidFile, process.pid + 1)).toBe(process.pid);
    expect(fs.readFileSync(pidFile, 'utf8')).toBe(String(process.pid));
  });

  it('replaces a file left by a dead process, and an unreadable one', () => {
    const { pidFile } = tempHome();
    const dead = spawnSync(process.execPath, ['-e', '']).pid!;
    fs.writeFileSync(pidFile, String(dead));
    expect(claimPidFile(pidFile, process.pid)).toBeNull();
    expect(fs.readFileSync(pidFile, 'utf8')).toBe(String(process.pid));

    fs.writeFileSync(pidFile, 'not a pid');
    expect(claimPidFile(pidFile, process.pid)).toBeNull();
    expect(fs.readFileSync(pidFile, 'utf8')).toBe(String(process.pid));
  });

  it('release removes only its own file', () => {
    const { pidFile } = tempHome();
    fs.writeFileSync(pidFile, String(process.pid));
    releasePidFile(pidFile, process.pid + 1);
    expect(fs.existsSync(pidFile)).toBe(true);
    releasePidFile(pidFile, process.pid);
    expect(fs.existsSync(pidFile)).toBe(false);
  });
});

describe.skipIf(process.platform === 'win32' || !fs.existsSync(DIST))(
  'one daemon per socket',
  () => {
    const children: ChildProcess[] = [];
    afterEach(async () => {
      for (const c of children) if (c.exitCode === null) c.kill('SIGKILL');
      await waitFor(() => children.every((c) => c.exitCode !== null || c.signalCode !== null));
      children.length = 0;
    });

    it('four started at once leave exactly one, holding the PID file and the socket', async () => {
      const t = tempHome();
      for (let i = 0; i < 4; i++) {
        children.push(spawn(process.execPath, [DIST], { env: t.env, stdio: 'ignore' }));
      }
      const running = () => children.filter((c) => c.exitCode === null && c.signalCode === null);
      expect(await waitFor(() => running().length === 1 && socketAnswers(t.sock))).toBe(true);
      // The losers settle, then the survivor must still own both files.
      await new Promise((r) => setTimeout(r, 500));

      const [winner] = running();
      expect(running()).toHaveLength(1);
      expect(children.filter((c) => c !== winner).map((c) => c.exitCode)).toEqual([0, 0, 0]);
      expect(fs.readFileSync(t.pidFile, 'utf8')).toBe(String(winner.pid));
      expect(await socketAnswers(t.sock)).toBe(true);
    }, 30_000);

    it('a late starter never takes over a socket that still answers', async () => {
      const t = tempHome();
      const first = spawn(process.execPath, [DIST], { env: t.env, stdio: 'ignore' });
      children.push(first);
      expect(await waitFor(() => socketAnswers(t.sock))).toBe(true);
      // The serving daemon's PID file is gone (a loser of an earlier race deleted it).
      fs.unlinkSync(t.pidFile);

      const second = spawnSync(process.execPath, [DIST], {
        env: t.env,
        encoding: 'utf8',
        timeout: 10_000,
      });

      expect(second.status).toBe(0);
      expect(second.stderr).toContain('Daemon already running');
      expect(alive(first.pid!)).toBe(true);
      expect(await socketAnswers(t.sock)).toBe(true);
    }, 30_000);
  },
);

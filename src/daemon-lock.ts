/**
 * Single-instance guard for the daemon.
 *
 * Every session's proxy spawns a daemon when it finds no socket, and a supervisor may start
 * one too, so after a reboot several start within the same second. The PID file is claimed
 * with an exclusive create before anything slow happens (models take seconds to load), and
 * a process only ever removes files it owns: a daemon that loses must not take the winner's
 * PID file or socket with it.
 */

import fs from 'fs';
import net from 'net';

function readPid(pidPath: string): number | null {
  try {
    const pid = parseInt(fs.readFileSync(pidPath, 'utf8'), 10);
    return Number.isInteger(pid) && pid > 0 ? pid : null;
  } catch {
    return null;
  }
}

function processAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    // EPERM: it exists but belongs to someone else. Only ESRCH means gone.
    return (err as NodeJS.ErrnoException).code !== 'ESRCH';
  }
}

/**
 * Claim the PID file for `pid`. Returns null when claimed, or the pid of the live process
 * that already holds it. A file left by a dead process (or unreadable) is replaced.
 */
export function claimPidFile(pidPath: string, pid = process.pid): number | null {
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      fs.writeFileSync(pidPath, String(pid), { flag: 'wx' });
      return null;
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code !== 'EEXIST') throw err;
    }
    const holder = readPid(pidPath);
    if (holder === pid) return null;
    if (holder !== null && processAlive(holder)) return holder;
    try {
      fs.unlinkSync(pidPath);
    } catch {
      /* another starter removed it first */
    }
  }
  throw new Error(`Could not claim ${pidPath}`);
}

/** Remove the PID file, only if it still names `pid`. */
export function releasePidFile(pidPath: string, pid = process.pid): void {
  if (readPid(pidPath) !== pid) return;
  try {
    fs.unlinkSync(pidPath);
  } catch {
    /* ignore */
  }
}

/** Whether something accepts connections on the socket (a daemon is serving it). */
export function socketAnswers(socketPath: string, timeoutMs = 1000): Promise<boolean> {
  return new Promise((resolve) => {
    const sock = net.createConnection(socketPath);
    const done = (answer: boolean) => {
      sock.destroy();
      resolve(answer);
    };
    sock.setTimeout(timeoutMs, () => done(false));
    sock.once('connect', () => done(true));
    sock.once('error', () => done(false));
  });
}

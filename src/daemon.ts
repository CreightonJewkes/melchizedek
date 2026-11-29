/**
 * Singleton daemon — shares DB, embedders, reranker, and workers across
 * all Claude Code sessions via a Unix socket.
 *
 * Each incoming connection gets its own lightweight McpServer instance
 * that reuses the shared resources.
 */

import net from 'net';
import fs from 'fs';
import {
  openDatabase,
  closeDatabase,
  setStat,
  drainPendingVecCleanup,
  flushAllStats,
  hasPendingEmbeddings,
  maintainVectors,
} from './db.js';
import { backfillExistingSessions, detectOrphanedSessions } from './indexer.js';
import { createTextEmbedder, createCodeEmbedder } from './embedder.js';
import { detectRerankerBackend } from './reranker.js';
import { getConfig } from './config.js';
import { EmbedOrchestrator } from './embed-orchestrator.js';
import { reconcileVecTables } from './migration.js';
import { SocketTransport, splitFirstLine } from './socket-transport.js';
import { createServer, knownSessionId } from './server.js';
import { initLogger, logger } from './logger.js';
import { claimPidFile, releasePidFile, socketAnswers } from './daemon-lock.js';
import type { Embedder, Reranker, SearchContext } from './models.js';
import {
  DAEMON_DIR,
  DAEMON_SOCKET_PATH,
  DAEMON_PID_PATH,
  EMBED_INTERVAL_MS,
  VECTOR_MAINTENANCE_MS,
} from './constants.js';

interface RegisterMessage {
  type: 'register';
  project: string;
  sessionId?: string;
}

const P = 'daemon';

/** A register line (project path and session id) is small; more than this is not one. */
const MAX_REGISTER_BYTES = 64 * 1024;

function logMemory(label: string): void {
  const mem = process.memoryUsage();
  const rss = (mem.rss / 1024 / 1024).toFixed(1);
  const heap = (mem.heapUsed / 1024 / 1024).toFixed(1);
  logger.info(P, `RSS=${rss} MB, heap=${heap} MB — ${label}`);
}

function unlinkSocket(): void {
  // Named pipes on Windows are auto-cleaned — only unlink Unix sockets
  if (process.platform !== 'win32') {
    try {
      fs.unlinkSync(DAEMON_SOCKET_PATH);
    } catch {
      /* ignore */
    }
  }
}

/**
 * Become the one daemon, or exit 0 because another already is (often one a proxy started
 * first), so a supervisor that restarts only on failure leaves it be. The PID file is
 * claimed before anything slow, and a socket that still answers is never unlinked: its
 * daemon is serving sessions even if its PID file is gone.
 */
async function becomeTheDaemon(): Promise<void> {
  const holder = claimPidFile(DAEMON_PID_PATH);
  if (holder !== null) {
    logger.warn(P, `Daemon already running (pid ${holder})`);
    process.exit(0);
  }
  process.on('exit', releaseDaemonFiles);
  if (process.platform !== 'win32' && fs.existsSync(DAEMON_SOCKET_PATH)) {
    if (await socketAnswers(DAEMON_SOCKET_PATH)) {
      logger.warn(P, 'Daemon already running (its socket answers)');
      process.exit(0);
    }
    logger.info(P, 'Cleaning stale socket');
    unlinkSocket();
  }
}

let ownsSocket = false;

/** Remove the socket and PID file, each only if this process owns it. */
function releaseDaemonFiles(): void {
  if (ownsSocket) unlinkSocket();
  ownsSocket = false;
  releasePidFile(DAEMON_PID_PATH);
}

// --- Main entry point ---

// NOTE: don't use import.meta.url check — esbuild bundles server.ts into this file,
// and import.meta.url would match in both (causing server main to also run).
const isMainModule =
  (process.argv[1]?.endsWith('/daemon.js') ||
    process.argv[1]?.endsWith('\\daemon.js') ||
    process.argv[1]?.endsWith('/melchizedek-daemon')) ??
  false;

if (isMainModule) {
  (async () => {
    fs.mkdirSync(DAEMON_DIR, { recursive: true });
    await becomeTheDaemon();

    const cfg = getConfig();
    initLogger({ level: cfg.logLevel });

    const { db, vecEnabled } = openDatabase(cfg.dbPath);
    logMemory('daemon startup');

    // Shared text embedder
    let embedderText: Embedder | null = null;
    if (cfg.embeddingsEnabled) {
      embedderText = await createTextEmbedder({
        embeddingBackend: cfg.embeddingTextBackend,
        embeddingModel: cfg.embeddingTextModel,
        ollamaBaseUrl: cfg.ollamaBaseUrl,
        windows: cfg.embeddingTextWindows,
      });
      if (embedderText) {
        logMemory('after text embedder load');
        logger.info(
          P,
          `Text embedder initialized (${embedderText.modelId()}, ${embedderText.dimensions()}d)`,
        );
        if (vecEnabled) reconcileVecTables(db, embedderText, '_text');
      } else {
        logger.info(P, 'Text embedder not available — BM25 only');
      }
    }

    // Shared reranker
    let reranker: Reranker | null = null;
    if (cfg.rerankerEnabled) {
      const detected = await detectRerankerBackend(cfg);
      if (detected) {
        reranker = detected.reranker;
        logMemory('after reranker load');
        logger.info(P, `Reranker initialized (${detected.backend})`);
      } else {
        logger.info(P, 'Reranker not available — search without reranking');
      }
    }

    // Shared orchestrator
    const orch = new EmbedOrchestrator(cfg.dbPath, db);

    // Shared search context (mutated when code embedder loads)
    const searchContext: SearchContext = {
      embedderText,
      embedderCode: null,
      reranker,
      vecTextEnabled: vecEnabled,
      vecCodeEnabled: false,
      autoFuzzyThreshold: cfg.autoFuzzyThreshold,
    };

    // Track active connections for cleanup
    const connections = new Set<net.Socket>();

    // Create Unix socket server
    const socketServer = net.createServer((clientSocket) => {
      connections.add(clientSocket);
      let registered = false;
      let head = Buffer.alloc(0);

      clientSocket.on('data', async (chunk: Buffer) => {
        if (registered) return; // After register, SocketTransport handles data

        // Bytes, not strings: a multibyte character split across chunks stays whole.
        head = Buffer.concat([head, chunk]);
        const first = splitFirstLine(head);
        if (!first) {
          if (head.length > MAX_REGISTER_BYTES) clientSocket.destroy();
          return;
        }
        const { line, rest } = first;

        try {
          const msg = JSON.parse(line) as RegisterMessage;
          if (msg.type !== 'register') {
            clientSocket.write(
              JSON.stringify({ type: 'error', message: 'Expected register' }) + '\n',
            );
            clientSocket.end();
            return;
          }

          registered = true;
          clientSocket.write(JSON.stringify({ type: 'registered' }) + '\n');

          // Remove our 'data' listener — SocketTransport will take over
          clientSocket.removeAllListeners('data');

          // Per-connection McpServer: its own project and session, the shared search context
          // (so the code embedder, loaded later, reaches every connection) and orchestrator.
          const { server, setEmbeddingInProgress } = createServer(cfg, db, {
            searchContext,
            currentProject: msg.project,
            currentSession: knownSessionId(msg.sessionId),
            orchestrator: orch,
            mode: 'daemon',
          });

          const unsubscribe = orch.onStatusChange((status) => {
            setEmbeddingInProgress(status.active);
          });
          clientSocket.once('close', unsubscribe);

          const transport = new SocketTransport(clientSocket);
          await server.connect(transport);

          // If there was data after the register line, push it back
          if (rest.length > 0) {
            clientSocket.emit('data', rest);
          }

          clientSocket.on('close', () => {
            connections.delete(clientSocket);
          });
        } catch {
          clientSocket.write(
            JSON.stringify({ type: 'error', message: 'Invalid register message' }) + '\n',
          );
          clientSocket.end();
        }
      });

      clientSocket.on('error', () => {
        connections.delete(clientSocket);
      });

      clientSocket.on('close', () => {
        connections.delete(clientSocket);
      });
    });

    // Losing the bind to another daemon is not a failure, and nothing of its is touched.
    socketServer.on('error', (err: NodeJS.ErrnoException) => {
      if (err.code === 'EADDRINUSE') {
        logger.warn(P, 'Daemon already running (socket in use)');
        process.exit(0);
      }
      logger.error(P, 'Socket server error:', err);
      process.exit(1);
    });

    socketServer.listen(DAEMON_SOCKET_PATH, () => {
      ownsSocket = true;
      logger.info(P, `Listening on ${DAEMON_SOCKET_PATH} (pid ${process.pid})`);
      logMemory('server ready');
    });

    // Cleanup on shutdown
    let shuttingDown = false;
    const shutdown = (signal?: string) => {
      if (shuttingDown) return;
      shuttingDown = true;
      logger.info(P, `Shutting down${signal ? ` (${signal})` : ''}`);

      orch.abort();
      socketServer.close();
      flushAllStats();

      for (const conn of connections) {
        conn.destroy();
      }
      connections.clear();

      releaseDaemonFiles();

      setTimeout(() => process.exit(0), 500).unref();
      // A clean close checkpoints the WAL, so a stopped daemon leaves no -wal file that
      // would corrupt a rollback restoring memory.db by copy.
      try {
        closeDatabase(db);
      } catch (err) {
        logger.warn(P, 'Database close failed:', err);
      }
    };

    process.on('SIGTERM', () => shutdown('SIGTERM'));
    process.on('SIGINT', () => shutdown('SIGINT'));

    // Background tasks: backfill + embedding
    setImmediate(async () => {
      try {
        const drained = drainPendingVecCleanup(db);
        if (drained > 0)
          logger.info(P, `Removed ${drained} vectors queued by sqlite-vec-less writers`);

        const result = backfillExistingSessions(db, cfg.jsonlDir);
        logger.info(
          P,
          `Backfill complete: ${result.scanned} scanned, ${result.indexed} indexed, ${result.skipped} skipped, ${result.errors} errors`,
        );
        logMemory('after backfill');

        const orphanResult = detectOrphanedSessions(db, cfg.syncPurge);
        setStat(db, 'orphaned_sessions', String(orphanResult.orphanedCount));
        if (orphanResult.orphanedCount > 0) {
          // Sessions whose transcript is gone are normal (the database is the archive); only a
          // purge, which deletes them, is worth a warning.
          logger[orphanResult.purgedCount > 0 ? 'warn' : 'info'](
            P,
            `Orphaned sessions: ${orphanResult.orphanedCount} detected, ${orphanResult.purgedCount} purged`,
          );
        }
      } catch (err) {
        logger.error(P, 'Startup indexing error:', err);
      }

      const jobs = {
        textEnabled: !!embedderText && vecEnabled,
        codeEnabled: cfg.embeddingsEnabled && cfg.embeddingCodeEnabled && vecEnabled,
        logLevel: cfg.logLevel,
        config: {
          embeddingTextBackend: cfg.embeddingTextBackend,
          embeddingTextModel: cfg.embeddingTextModel,
          embeddingTextWindows: cfg.embeddingTextWindows,
          embeddingCodeBackend: cfg.embeddingCodeBackend,
          embeddingCodeModel: cfg.embeddingCodeModel,
          ollamaBaseUrl: cfg.ollamaBaseUrl,
        },
      };
      await orch.runAllJobs(jobs);

      // The hourly rescan, vector upkeep and continuous embedding share the orchestrator's single flight,
      // so the sweep never runs while a worker publishes. Chunks indexed by hooks after
      // startup get vectors within one interval plus one job. The timers are armed
      // whatever the startup steps did, and the single flight never rejects, so one
      // failed pass cannot stop the daemon or its upkeep.
      const maintain = () =>
        orch.runExclusive(async () => {
          // Transcripts no hook reported (a headless run, a session killed mid-turn) are
          // picked up here; unchanged files cost a stat each.
          const scan = backfillExistingSessions(db, cfg.jsonlDir);
          if (scan.indexed > 0) logger.info(P, `Rescan: ${scan.indexed} transcripts indexed`);
          const r = maintainVectors(db);
          if (r.orphanVectors || r.danglingMaps || r.compacted.length) {
            logger.info(
              P,
              `Vector upkeep: ${r.orphanVectors} orphan vectors, ${r.danglingMaps} dangling maps removed; compacted ${r.compacted.join(', ') || 'none'}`,
            );
          }
        });
      await maintain();
      setInterval(() => void maintain(), VECTOR_MAINTENANCE_MS).unref();
      setInterval(() => {
        try {
          const pending =
            (jobs.textEnabled && hasPendingEmbeddings(db, '_text')) ||
            (jobs.codeEnabled && hasPendingEmbeddings(db, '_code'));
          if (pending && !orch.isBusy()) void orch.runAllJobs(jobs);
        } catch (err) {
          logger.warn(P, 'Pending-embedding check failed:', err);
        }
      }, EMBED_INTERVAL_MS).unref();

      try {
        // Lazy-load code embedder
        if (cfg.embeddingsEnabled && cfg.embeddingCodeEnabled && vecEnabled) {
          const codeEmb = await createCodeEmbedder({
            embeddingBackend: cfg.embeddingCodeBackend,
            embeddingModel: cfg.embeddingCodeModel,
            ollamaBaseUrl: cfg.ollamaBaseUrl,
          });
          if (codeEmb) {
            searchContext.embedderCode = codeEmb;
            searchContext.vecCodeEnabled = true;
            logMemory('after code embedder load');
            logger.info(
              P,
              `Code vector search enabled (${codeEmb.modelId()}, ${codeEmb.dimensions()}d)`,
            );
          }
        }
      } catch (err) {
        logger.error(P, 'Code embedder load error:', err);
      }
    });
  })().catch((err) => {
    logger.error(P, 'Fatal error:', err);
    process.exit(1);
  });
}

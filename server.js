/**
 * Label Diff Scanner — Express + ppu-paddle-ocr + Sharp backend
 * Run:  node server.js
 * Open: http://localhost:8000
 */

'use strict';

const path = require('path');
const express = require('express');
const multer = require('multer');
const sharp = require('sharp');
const { Worker } = require('worker_threads');

const app = express();
const PORT = 8000;
const upload = multer({ storage: multer.memoryStorage() });

// ─── Logging helper ────────────────────────────────────────────────────────────

function log(...args) {
  const ts = new Date().toISOString().replace('T', '  ').slice(0, -1);
  console.log(`${ts}  INFO `, ...args);
}

// =============================================================================
//  OCR WORKER POOL
// =============================================================================

const NUM_WORKERS = 2;
const workers = [];
let workersReady = 0;
let requestId = 0;
const pendingRequests = new Map(); // id → { resolve, reject }

/**
 * Create a worker thread and wire up its message handlers.
 */
function spawnWorker(index) {
  const w = new Worker(path.join(__dirname, 'ocr-worker.js'));

  w.on('message', (msg) => {
    if (msg.type === 'ready') {
      workersReady++;
      log(`Worker ${index} (thread ${w.threadId}): ppu-paddle-ocr ready`);
    } else if (msg.type === 'result') {
      const pending = pendingRequests.get(msg.id);
      if (pending) {
        pendingRequests.delete(msg.id);
        if (msg.error) {
          pending.reject(new Error(msg.error));
        } else {
          pending.resolve({
            words: msg.words,
            scale: msg.scale,
            origW: msg.origW,
            origH: msg.origH,
          });
        }
      }
    }
  });

  w.on('error', (err) => {
    console.error(`Worker ${index} error:`, err);
  });

  w.on('exit', (code) => {
    if (code !== 0) console.error(`Worker ${index} exited with code ${code}`);
  });

  return w;
}

/**
 * Send an image buffer to a worker for OCR processing.
 * Returns a Promise<{ words, scale, origW, origH }>.
 */
function runOCR(workerIndex, imageBuffer) {
  const id = ++requestId;
  return new Promise((resolve, reject) => {
    pendingRequests.set(id, { resolve, reject });
    workers[workerIndex].postMessage({
      type: 'ocr',
      id,
      imageBuffer,
    });
  });
}

// =============================================================================
//  IMAGE HELPERS
// =============================================================================

/**
 * Generate a preprocessed preview PNG as a base64 string.
 * Equivalent to Python's _preprocess_for_preview + _to_b64.
 */
async function preprocessForPreview(imageBuffer) {
  const meta = await sharp(imageBuffer).metadata();
  const origW = meta.width;
  const origH = meta.height;

  let pipeline = sharp(imageBuffer)
    .grayscale()
    .normalize();

  // Upscale small images
  const target = 1400;
  if (Math.max(origH, origW) < target) {
    const sc = target / Math.max(origH, origW);
    pipeline = pipeline.resize({
      width: Math.round(origW * sc),
      height: Math.round(origH * sc),
      fit: 'fill',
      kernel: sharp.kernel.cubic,
    });
  }

  // Sharpen (unsharp mask equivalent)
  pipeline = pipeline.sharpen({ sigma: 3, m1: 1.7, m2: 0.7 });

  const buf = await pipeline.png().toBuffer();
  return buf.toString('base64');
}

// =============================================================================
//  DIFF LOGIC  (direct port from Python)
// =============================================================================

const SIM_THRESHOLD = 0.82;
const SPATIAL_RADIUS = 0.12;

function clean(text) {
  return text.toLowerCase().replace(/[^a-z0-9]/g, '');
}

function levenshtein(a, b) {
  if (a === b) return 0;
  if (!a.length) return b.length;
  if (!b.length) return a.length;

  let prev = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (const ca of a) {
    const curr = [prev[0] + 1];
    for (let j = 1; j <= b.length; j++) {
      curr.push(Math.min(
        prev[j] + 1,
        curr[j - 1] + 1,
        prev[j - 1] + (ca !== b[j - 1] ? 1 : 0),
      ));
    }
    prev = curr;
  }
  return prev[b.length];
}

function similarity(a, b) {
  const ca = clean(a);
  const cb = clean(b);
  if (!ca.length && !cb.length) return 1.0;
  if (!ca.length || !cb.length) return 0.0;
  return 1.0 - levenshtein(ca, cb) / Math.max(ca.length, cb.length);
}

function center(word, imgW, imgH) {
  const b = word.bbox;
  return [(b.x + b.w / 2) / imgW, (b.y + b.h / 2) / imgH];
}

/**
 * Spatial proximity matching diff.
 *
 * For every reference word find the nearest unmatched scan word within
 * SPATIAL_RADIUS (normalised canvas units). If similarity >= SIM_THRESHOLD
 * they are paired as match/modified; everything else is removed/added.
 */
function smartDiff(wa, wb, refH, refW, userH, userW) {
  // Pre-compute centres for all scan words
  const wbCentres = wb.map((w) => center(w, userW, userH));

  const matchedB = new Set();
  const refMatches = new Map(); // ref_idx → scan_idx

  // Pass 1 — greedy nearest-neighbour
  const candidates = [];
  for (let i = 0; i < wa.length; i++) {
    const [cxA, cyA] = center(wa[i], refW, refH);
    for (let j = 0; j < wbCentres.length; j++) {
      const [cxB, cyB] = wbCentres[j];
      const dist = Math.sqrt((cxA - cxB) ** 2 + (cyA - cyB) ** 2);
      if (dist <= SPATIAL_RADIUS) {
        const sim = similarity(wa[i].text, wb[j].text);
        if (sim >= SIM_THRESHOLD) {
          candidates.push({ dist, i, j, sim });
        }
      }
    }
  }

  // Sort by dist — greedily assign closest pairs first
  candidates.sort((a, b) => a.dist - b.dist);
  for (const { i, j } of candidates) {
    if (!refMatches.has(i) && !matchedB.has(j)) {
      refMatches.set(i, j);
      matchedB.add(j);
    }
  }

  // Build output
  const out = [];
  for (let i = 0; i < wa.length; i++) {
    if (refMatches.has(i)) {
      const j = refMatches.get(i);
      const sim = similarity(wa[i].text, wb[j].text);
      if (sim >= 1.0) {
        out.push({ type: 'match', ref: wa[i], user: wb[j] });
      } else {
        out.push({ type: 'modified', ref: wa[i], user: wb[j], similarity: Math.round(sim * 1000) / 1000 });
      }
    } else {
      out.push({ type: 'removed', word: wa[i] });
    }
  }

  for (let j = 0; j < wb.length; j++) {
    if (!matchedB.has(j)) {
      out.push({ type: 'added', word: wb[j] });
    }
  }

  return out;
}

// =============================================================================
//  ROUTES
// =============================================================================

// Serve static files
app.use(express.static(path.join(__dirname, 'static')));

// Health check
app.get('/health', (_req, res) => {
  res.json({ status: 'ok', workers_ready: workersReady >= NUM_WORKERS });
});

// Main comparison endpoint
app.post('/compare', upload.fields([
  { name: 'ref_image', maxCount: 1 },
  { name: 'user_image', maxCount: 1 },
]), async (req, res) => {
  try {
    if (workersReady < NUM_WORKERS) {
      return res.status(503).json({ detail: 'OCR workers are still starting — please retry.' });
    }

    const refFile = req.files['ref_image']?.[0];
    const userFile = req.files['user_image']?.[0];
    if (!refFile || !userFile) {
      return res.status(400).json({ detail: 'Both ref_image and user_image are required.' });
    }

    const refBuffer = refFile.buffer;
    const userBuffer = userFile.buffer;

    // Get original dimensions
    const [refMeta, userMeta] = await Promise.all([
      sharp(refBuffer).metadata(),
      sharp(userBuffer).metadata(),
    ]);
    const refW = refMeta.width, refH = refMeta.height;
    const userW = userMeta.width, userH = userMeta.height;

    log('Dispatching both images to OCR workers in parallel…');
    const t0 = Date.now();

    // Run OCR on both images in parallel using two worker threads
    const [refResult, userResult] = await Promise.all([
      runOCR(0, refBuffer),
      runOCR(1, userBuffer),
    ]);

    const elapsed = ((Date.now() - t0) / 1000).toFixed(2);
    log(`Parallel OCR complete in ${elapsed}s`);

    const refWords = refResult.words;
    const userWords = userResult.words;
    log(`ref: ${refWords.length} words  user: ${userWords.length} words`);

    // Diff
    const diff = smartDiff(refWords, userWords, refH, refW, userH, userW);
    const removed = diff.filter((d) => d.type === 'removed').length;
    const added = diff.filter((d) => d.type === 'added').length;
    const modified = diff.filter((d) => d.type === 'modified').length;
    log(`Diff — ${modified} modified  ${removed} removed  ${added} added`);

    // Generate preview images
    const [refPreview, userPreview] = await Promise.all([
      preprocessForPreview(refBuffer),
      preprocessForPreview(userBuffer),
    ]);

    res.json({
      diff,
      ref_word_count: refWords.length,
      user_word_count: userWords.length,
      removed_count: removed,
      added_count: added,
      modified_count: modified,
      ocr_time_s: parseFloat(elapsed),
      ref_size: { w: refW, h: refH },
      user_size: { w: userW, h: userH },
      ref_preview: refPreview,
      user_preview: userPreview,
    });
  } catch (err) {
    console.error('Compare error:', err);
    res.status(500).json({ detail: err.message || 'Internal server error' });
  }
});

// =============================================================================
//  STARTUP
// =============================================================================

async function start() {
  log(`Starting ${NUM_WORKERS} OCR worker threads…`);

  for (let i = 0; i < NUM_WORKERS; i++) {
    workers.push(spawnWorker(i));
  }

  // Wait for all workers to initialise (max 60s)
  await new Promise((resolve, reject) => {
    const timeout = setTimeout(() => reject(new Error('Worker init timed out')), 60_000);
    const check = setInterval(() => {
      if (workersReady >= NUM_WORKERS) {
        clearInterval(check);
        clearTimeout(timeout);
        resolve();
      }
    }, 200);
  });

  log('All OCR workers ready.');

  app.listen(PORT, () => {
    log(`Label Diff Scanner running at http://localhost:${PORT}`);
  });
}

start().catch((err) => {
  console.error('Failed to start:', err);
  process.exit(1);
});

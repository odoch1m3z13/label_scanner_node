/**
 * OCR Worker Thread — runs Tesseract.js in a dedicated thread.
 *
 * Receives image buffers via parentPort messages, preprocesses with Sharp,
 * runs OCR, and returns word-level results back to the main thread.
 */

'use strict';

const { parentPort } = require('worker_threads');
const Tesseract = require('tesseract.js');
const sharp = require('sharp');

let worker = null;

/** Initialise the Tesseract worker once on thread start. */
async function init() {
  worker = await Tesseract.createWorker('eng', 1, {
    // suppress verbose logging
    logger: () => {},
  });
  // Set parameters for better label text recognition
  await worker.setParameters({
    tessedit_pageseg_mode: Tesseract.PSM.AUTO,
  });
  parentPort.postMessage({ type: 'ready' });
}

/**
 * Preprocess an image buffer (CLAHE-like normalisation + upscale + sharpen).
 * Returns { processedBuffer, scale, origWidth, origHeight }.
 */
async function preprocess(imageBuffer) {
  // Get original dimensions
  const meta = await sharp(imageBuffer).metadata();
  const origW = meta.width;
  const origH = meta.height;

  let pipeline = sharp(imageBuffer)
    .grayscale()
    .normalize();          // stretch histogram — similar to CLAHE

  // Upscale small images to ~1400px on longest side (matches Python behaviour)
  let scale = 1.0;
  const target = 1400;
  if (Math.max(origH, origW) < target) {
    scale = target / Math.max(origH, origW);
    pipeline = pipeline.resize({
      width: Math.round(origW * scale),
      height: Math.round(origH * scale),
      fit: 'fill',
      kernel: sharp.kernel.cubic,
    });
  }

  // Sharpen (equivalent to unsharp mask with OpenCV addWeighted)
  pipeline = pipeline.sharpen({ sigma: 3, m1: 1.7, m2: 0.7 });

  const processedBuffer = await pipeline.png().toBuffer();
  return { processedBuffer, scale, origW, origH };
}

/**
 * Parse Tesseract word-level results into our standard format:
 * [{ text, conf, bbox: {x,y,w,h}, polygon: [[x,y],...] }, ...]
 *
 * Coordinates are mapped back to original image scale.
 */
function parseResults(tesseractData, scale, origW, origH) {
  const words = [];
  if (!tesseractData || !tesseractData.data || !tesseractData.data.words) {
    return words;
  }

  for (const w of tesseractData.data.words) {
    if (w.confidence < 50) continue;            // skip low-confidence (< 0.50)

    const text = w.text.trim();
    if (!text || text.length < 2) continue;

    // Map scaled coordinates back to original image space
    const x = w.bbox.x0 / scale;
    const y = w.bbox.y0 / scale;
    const bw = (w.bbox.x1 - w.bbox.x0) / scale;
    const bh = (w.bbox.y1 - w.bbox.y0) / scale;

    // Clamp to image bounds
    const cx = Math.max(0, Math.min(x, origW));
    const cy = Math.max(0, Math.min(y, origH));
    const cw = Math.min(bw, origW - cx);
    const ch = Math.min(bh, origH - cy);

    words.push({
      text,
      conf: Math.round(w.confidence / 100 * 1000) / 1000,  // normalise to 0–1
      bbox: {
        x: Math.round(cx),
        y: Math.round(cy),
        w: Math.round(cw),
        h: Math.round(ch),
      },
      polygon: [
        [Math.round(cx), Math.round(cy)],
        [Math.round(cx + cw), Math.round(cy)],
        [Math.round(cx + cw), Math.round(cy + ch)],
        [Math.round(cx), Math.round(cy + ch)],
      ],
    });
  }

  // Sort by reading order: row band (y // 20), then x
  words.sort((a, b) => {
    const rowA = Math.floor(a.bbox.y / 20);
    const rowB = Math.floor(b.bbox.y / 20);
    if (rowA !== rowB) return rowA - rowB;
    return a.bbox.x - b.bbox.x;
  });

  return words;
}

/** Handle incoming messages from the main thread. */
parentPort.on('message', async (msg) => {
  if (msg.type === 'ocr') {
    try {
      const { processedBuffer, scale, origW, origH } = await preprocess(msg.imageBuffer);
      const result = await worker.recognize(processedBuffer);
      const words = parseResults(result, scale, origW, origH);
      parentPort.postMessage({
        type: 'result',
        id: msg.id,
        words,
        scale,
        origW,
        origH,
      });
    } catch (err) {
      parentPort.postMessage({
        type: 'result',
        id: msg.id,
        words: [],
        scale: 1,
        origW: 0,
        origH: 0,
        error: err.message,
      });
    }
  }
});

// Start initialisation
init().catch((err) => {
  console.error('OCR Worker init failed:', err);
  process.exit(1);
});

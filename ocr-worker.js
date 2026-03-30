/**
 * OCR Worker Thread — runs ppu-paddle-ocr in a dedicated thread.
 *
 * Receives image buffers via parentPort messages, preprocesses with Sharp,
 * runs OCR, and returns word-level results back to the main thread.
 */

'use strict';

const { parentPort } = require('worker_threads');
const sharp = require('sharp');

let worker = null;

/** Initialise the Paddle OCR worker once on thread start. */
async function init() {
  const { PaddleOcrService } = await import('ppu-paddle-ocr');
  worker = new PaddleOcrService({
    debugging: { debug: false, verbose: false },
  });
  await worker.initialize();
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
  // ppu-paddle-ocr expects an ArrayBuffer, not a Node Buffer.
  // Passing a Buffer falls into the Canvas branch and crashes with
  // "image.getContext is not a function".
  const processedArrayBuffer = processedBuffer.buffer.slice(
    processedBuffer.byteOffset,
    processedBuffer.byteOffset + processedBuffer.byteLength,
  );
  return { processedBuffer: processedArrayBuffer, scale, origW, origH };
}

/**
 * Parse ppu-paddle-ocr flattened results into our standard format:
 * [{ text, conf, bbox: {x,y,w,h} }, ...]
 *
 * `ocrResult` is the object returned by worker.recognize(buf, { flatten: true }):
 *   { text: string, results: [{text, box: {x,y,width,height}, confidence},...], confidence }
 *
 * Coordinates are mapped back to original image scale.
 */
function parseResults(ocrResult, scale, origW, origH) {
  const words = [];

  // recognize({flatten:true}) → { text, results: [...], confidence }
  const items = ocrResult?.results;
  if (!Array.isArray(items) || items.length === 0) return words;

  for (const item of items) {
    if (item.confidence < 0.5) continue;   // skip low-confidence

    const text = (item.text || '').trim();
    if (!text || text.length < 2) continue;

    // box is { x, y, width, height } in the upscaled image space
    const { x: bx, y: by, width: bw, height: bh } = item.box;

    // Map scaled coordinates back to original image space
    const x0 = bx / scale;
    const y0 = by / scale;
    const w0 = bw / scale;
    const h0 = bh / scale;

    // Clamp to image bounds
    const cx = Math.max(0, Math.min(x0, origW - 1));
    const cy = Math.max(0, Math.min(y0, origH - 1));
    const cw = Math.min(w0, origW - cx);
    const ch = Math.min(h0, origH - cy);

    words.push({
      text,
      conf: Math.round(item.confidence * 1000) / 1000,
      bbox: {
        x: Math.round(cx),
        y: Math.round(cy),
        w: Math.round(cw),
        h: Math.round(ch),
      },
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
      // Pass flatten:true so the result is { results:[{text,box,confidence},...] }
      // rather than the nested lines structure.
      const result = await worker.recognize(processedBuffer, { flatten: true });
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

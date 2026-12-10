// Pre- and post-processing ported from detect.ipynb (detect_objects).

export const INPUT_SIZE = 416;

// cv2.dnn.blobFromImage(frame, 1/255, (416,416), swapRB=True, crop=False)
// -> stretch to 416x416, RGB, values 0..1, layout [1, 3, 416, 416]
export function toBlob(rgba, size = INPUT_SIZE) {
  const area = size * size;
  const out = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    out[i] = rgba[i * 4] / 255;                // R
    out[i + area] = rgba[i * 4 + 1] / 255;     // G
    out[i + 2 * area] = rgba[i * 4 + 2] / 255; // B
  }
  return out;
}

// detections: Float32Array of rows [cx, cy, w, h, objectness, 80 class scores]
// Same filtering as the notebook: best class score > confThreshold, then NMS.
export function postprocess(detections, numClasses, width, height, confThreshold = 0.5, nmsThreshold = 0.4) {
  const stride = 5 + numClasses;
  const rows = detections.length / stride;
  const boxes = [], confidences = [], classIds = [];
  for (let r = 0; r < rows; r++) {
    const o = r * stride;
    let best = 0, bestScore = detections[o + 5];
    for (let c = 1; c < numClasses; c++) {
      const s = detections[o + 5 + c];
      if (s > bestScore) { bestScore = s; best = c; }
    }
    if (bestScore > confThreshold) {
      // box.astype(int) truncates toward zero, like Python's int()
      const cx = Math.trunc(detections[o] * width);
      const cy = Math.trunc(detections[o + 1] * height);
      const w = Math.trunc(detections[o + 2] * width);
      const h = Math.trunc(detections[o + 3] * height);
      boxes.push([Math.trunc(cx - w / 2), Math.trunc(cy - h / 2), w, h]);
      confidences.push(bestScore);
      classIds.push(best);
    }
  }
  const keep = nmsBoxes(boxes, confidences, confThreshold, nmsThreshold);
  return keep.map((i) => ({ box: boxes[i], confidence: confidences[i], classId: classIds[i] }));
}

// Greedy non-maximum suppression, as cv2.dnn.NMSBoxes (class-agnostic).
export function nmsBoxes(boxes, scores, scoreThreshold, nmsThreshold) {
  const order = scores
    .map((s, i) => [s, i])
    .filter(([s]) => s > scoreThreshold)
    .sort((a, b) => b[0] - a[0])
    .map(([, i]) => i);
  const keep = [];
  for (const i of order) {
    let ok = true;
    for (const k of keep) {
      if (iou(boxes[i], boxes[k]) > nmsThreshold) { ok = false; break; }
    }
    if (ok) keep.push(i);
  }
  return keep;
}

function iou([x1, y1, w1, h1], [x2, y2, w2, h2]) {
  const ix = Math.max(0, Math.min(x1 + w1, x2 + w2) - Math.max(x1, x2));
  const iy = Math.max(0, Math.min(y1 + h1, y2 + h2) - Math.max(y1, y2));
  const inter = ix * iy;
  const union = w1 * h1 + w2 * h2 - inter;
  return union > 0 ? inter / union : 0;
}

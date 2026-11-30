// Reading the pixels of an image, in the page or in the worker.
// Apart from core.js, so that browsers too old for the local model can still load the code of Qwen.
const MAX_PIXELS = 16e6;  // phones cannot draw larger canvases
export const UNREADABLE = "This browser cannot read that image. Try JPG, PNG or WebP (iPhone HEIC photos only open in Safari).";

/** Some privacy modes (Tor, LibreWolf, Firefox with resistFingerprinting) return random pixels without any error.
 *  An answer about random pixels would be invented, so it is refused. Small noise (Brave) changes nothing. */
export function canvasIsFaithful(ctx) {
  ctx.fillStyle = "rgb(200,40,90)";
  ctx.fillRect(0, 0, 4, 8);
  ctx.fillStyle = "rgb(20,160,230)";
  ctx.fillRect(4, 0, 4, 8);
  const d = ctx.getImageData(0, 0, 8, 8).data;
  for (let i = 0; i < d.length; i += 4) {
    const want = (i / 4) % 8 < 4 ? [200, 40, 90] : [20, 160, 230];
    if (want.some((x, c) => Math.abs(x - d[i + c]) > 4)) {
      throw new Error("A privacy setting of this browser (fingerprinting protection) hides the pixels of the image. Allow canvas access for this site, or use another browser.");
    }
  }
}

export function drawSize(width, height) {
  if (Math.min(width, height) < 64) throw new Error(`The image is too small (${width}x${height}): at least 64x64 is needed`);
  const shrink = Math.min(1, Math.sqrt(MAX_PIXELS / (width * height)));
  return { width, height, w: Math.max(1, Math.round(width * shrink)), h: Math.max(1, Math.round(height * shrink)) };
}

export function readPixels(ctx, image, size) {
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(image, 0, 0, size.w, size.h);
  return { ...size, data: ctx.getImageData(0, 0, size.w, size.h).data };
}

/** Opens the file in an <img>, which exists everywhere, and gives it to `use`. */
export async function withImage(file, use) {
  const img = new Image(), url = URL.createObjectURL(file);
  try {
    img.src = url;
    await img.decode().catch(() => { throw new Error(UNREADABLE); });
    return use(img);
  } finally {
    URL.revokeObjectURL(url);
  }
}

/** For browsers whose workers have no canvas. */
export const pagePixels = (file) => withImage(file, (img) => {
  const canvas = document.createElement("canvas"), ctx = canvas.getContext("2d", { willReadFrequently: true });
  canvas.width = canvas.height = 8;
  canvasIsFaithful(ctx);
  const size = drawSize(img.naturalWidth, img.naturalHeight);
  canvas.width = size.w;
  canvas.height = size.h;
  return readPixels(ctx, img, size);
});

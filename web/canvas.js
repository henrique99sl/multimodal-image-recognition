// Apart from core.js, so that browsers too old for the local model can still load the code of Qwen.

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

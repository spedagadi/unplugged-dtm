# Shadow deepen ("black stretch"): shader change, ready to apply

Target: `native/render/fused_shader.h`, `applyGradeCurve()` (around line 241).
Not applied yet: the repo drive was unmounted when this was written. Re-check the
surrounding text before patching.

## Current code (lift only)

```glsl
if (uMLS < 0.999 && x > 0.0 && x < uMLKnee) {
  float xs = uMLKnee * pow(x / uMLKnee, uMLS);
  float w = (uMLBlackFloor > 0.0) ? smoothstep(0.0, uMLBlackFloor, x) : 1.0;
  x = mix(x, xs, w);
}
```

`uMLS > 1` (deepen) never runs.

## Proposed addition (deepen branch, lift path unchanged)

```glsl
else if (uMLS > 1.001 && x > 0.0 && x < uMLKnee) {
  float t  = x / uMLKnee;
  float xs = uMLKnee * pow(t, uMLS);        // below identity for S > 1
  float w  = smoothstep(0.6, 1.0, t);       // hand back to identity near the knee
  x = mix(xs, x, w);                        // C1 at the knee, x = 0 stays 0
}
```

Checked numerically (CPU reference, knee 0.20 and 0.35, S 1.2 / 1.6 / 2.0):
monotone everywhere, slope 1.0 on both sides of the knee (no contour),
output 0 at input 0 (laser dimming unaffected), largest drop 0.013 to 0.088
in normalised SDR intensity.

Notes:
- Slope tends to 0 at black for S > 1, so the deepest tones merge. That is the
  intended "inky" effect; cap S (suggest ≤ 1.6 to start) so detail does not
  vanish entirely.
- No `uMLBlackFloor` protection on this branch: deepening towards 0 does not
  grey the image the way a lift does.
- Mapping from the signed head output s (−0.40..0) to S belongs in the grade
  controller, alongside the existing lift mapping. Start with
  `S = 1 + 0.6 * (−s / 0.40)` and tune by eye.
- Dither/deband must leave exact-zero pixels at zero, or deepened blacks gain
  noise and laser dimming stops engaging.

# Tolerances: what is drift and what is platform

Defaults (overridable per case with `tolerances`):

| quantity | default | meaning |
|---|---|---|
| `box_px` | 2 | each of x/y/w/h within ±2 px |
| `char_placement` edges | 1.5 px | each of l/t/r/b within ±1.5 px; box count exact |
| `angle_deg` | 1.0 | frame angle within ±1° |
| `gap_ratio`, `gap_span_px` | 1e-4 relative | ratio/span within 1e-4; `insert_at` and count exact |
| text / labels / order | exact | byte-for-byte; no tolerance |

## Accepted platform substitutions (not drift)

Cases are shaped so these never fire; if one does, the case is wrong.

1. **Skia vs fontdue raster metrics.** Rendered-glyph boxes differ by a pixel
   or two, so the corpus never pins boxes from rendered glyphs. Char-geometry
   cases use recorded decoder inputs (top-K lists, injected logits); the
   `recognition` kind is PC-hosted because it pins real inference output.
2. **JNI ncnn vs Rust ncnn low bits.** `detection` builds its prob stand-in
   from image bytes with an explicit `det_thresh`; `box_px` absorbs single
   boundary-pixel flips. `recognition` stays PC-hosted-only.
3. **Converged detection defaults: PC 0.25 / 0.7, mobile 0.25 / 0.70.** Cases
   always state `det_thresh`/`det_unclip`; runners must use the case values,
   never platform defaults, so a retune fails loudly.
4. **Synthetic images are pre-rendered PNGs.** No font/renderer/OS text stack
   is involved; byte-identical pixels on both hosts.
5. **Worker completion order.** Recognition fans lines out over threads; the
   harness compares the index-sorted batch. Same-host content is identical
   across runs (verified over all 9 recognition fixtures). Same-host variance,
   if it appears, is real drift: record it, do not widen `box_px`.
6. **`char_placement` has no platform substitution.** Inputs are recorded
   plain data and IEEE float ops; float32-vs-float64 noise is inside 1.5 px.
   The tap-jitter stream is NumPy-PCG64-specific; centre/cover are the
   load-bearing rates.

## Real drift (fails the suite)

Anything outside the above: changed box merge/sort order, ruby ratios, gap or
overlap fractions, fallback class order, LM back-off, kana epsilon/window,
example ja/en split, sense-group numbering, deinflection reasons or reachable
derivations, ruby body/term treatment, gap thresholds, geometry-source
priority or span conversion. For `char_placement`: an unclamped profile walk,
a swallowed placement exception, a guard-rail input that throws instead of
falling back, a changed box count, or a failed Tier-2 gate.

When extending the corpus, prove each addition by flipping one semantic and
watching the case fail, then reverting.

# Robust autofocus under poor seeing (> 2″)

Status: proposal
Scope: `chimera_autofocus/controllers/autofocus.py` (+ a tiny optional SExtractor plumbing note in core)
Author: design notes for `chimera-autofocus`

## 1. Problem

The current controller focuses by:

1. taking **one** exposure per focus position,
2. measuring the **single brightest** star's `FWHM_IMAGE` (SExtractor),
3. fitting a **parabola** to `FWHM` vs `position` over the full `start…end` grid,
4. moving the focuser to the parabola vertex.

This works when the seeing is small and stable, because then the focus curve is
deep and the FWHM minimum is sharp. It degrades badly when seeing is poor
(> 2″) and — worse — *variable*, which is exactly the regime we operate in at
several sites. The failure modes are structural, not tuning problems:

- **Single-star metric is dominated by atmospheric noise.** Under 2–4″ seeing
  the instantaneous FWHM of one star varies by tens of percent between
  successive exposures. A 9-point curve therefore samples 9 *different*
  atmospheres, not 9 points on one focus curve. The scatter between points is
  comparable to the curvature we are trying to fit.
- **FWHM is the wrong observable near best focus.** When seeing ≫ diffraction,
  `FWHM ≈ sqrt(FWHM_optics² + FWHM_seeing²)`. Near focus the optics term is
  small, so FWHM flattens against the seeing floor and becomes nearly
  insensitive to focus — precisely where we need sensitivity. Small FWHM noise
  → large vertex shifts.
- **A parabola is a poor global model.** The true defocus curve is a hyperbola:
  linear (V-shaped) in the well-defocused wings, rounded at the bottom by the
  seeing/diffraction floor. Fitting one parabola across the whole range lets the
  poorly-constrained, seeing-dominated bottom drag the vertex around.
- **No robustness gates.** The fit is accepted even if `a ≤ 0` (parabola opens
  down → the "best focus" is a *maximum*), if the vertex lands outside the
  sampled range (extrapolation), or if the RMS is huge. The only guards are a
  hard `minmax` clip and a fragile magic-number hack
  (`abs(FWHM - 4.18) <= 0.02`) that papers over a SExtractor failure mode.
- **The brightest star is the worst choice.** At good focus the brightest star
  is the most likely to be **saturated**, which corrupts its FWHM/shape exactly
  at the bottom of the curve. Border stars and cosmic rays are not excluded.
- **Fixed, non-adaptive throw.** `start/end/step` are static. In poor seeing you
  actually need a *wider* throw so the defocused wings dominate over the seeing
  floor — but the config can't react to conditions, and a single wide grid
  wastes points far from focus while under-sampling the minimum.

## 2. Design goals

1. Make the per-point measurement **insensitive to seeing fluctuations** by
   averaging over many stars and (optionally) several frames.
2. Use a focus observable that stays **monotone and near-linear in defocus**
   even for fat, defocused images.
3. Fit a model whose best-focus estimate comes from the **well-behaved wings**,
   not the seeing-limited bottom.
4. **Gate** the result and fail safe (return to the initial position) when the
   curve is not trustworthy, rather than slewing the focuser to a garbage vertex.
5. Keep it **backward compatible**: same `focus()` signature and
   `step_complete` event, new behaviour behind config flags, parabola path kept
   as a fallback.

## 3. Proposed algorithm

### 3.1 Metric: Half-Flux Diameter (HFD) instead of FWHM

Switch the primary focus observable from `FWHM_IMAGE` to **Half-Flux Diameter**,
the de-facto standard in FocusMax / NINA / ASCOM autofocus. HFD is the diameter
enclosing half of a source's flux. Its advantages in poor seeing:

- It is **near-linear in |defocus|** over a wide range and stays well defined for
  heavily defocused "donuts," where SExtractor's Gaussian FWHM breaks down (this
  is the origin of the 4.18 magic number).
- It is **far less sensitive to the atmospheric seeing floor** than FWHM near
  focus, so the curve keeps a usable slope through the minimum.
- It produces a clean, symmetric **V-curve** that a two-line or hyperbola fit
  models exactly.

We get it from SExtractor by adding `FLUX_RADIUS` to `PARAMETERS_LIST`. With
SExtractor's default `PHOT_FLUXFRAC = 0.5`, `FLUX_RADIUS` **is** the half-flux
radius, so `HFD = 2 · FLUX_RADIUS` (in pixels). Keep FWHM in the catalog too —
it's still useful for logging and the `minmax` sanity clip.

**One small core change is required** (done in this branch): the chimera catalog
*parser* `chimera/util/sexcatalog.py::_SE_keys` whitelists column names and
raises `WrongSExtractorfileError` on any it doesn't know, so `FLUX_RADIUS` (and
`SNR_WIN`, used for the S/N cut) must be registered there or the whole catalog
read fails. `ELLIPTICITY` is already registered. Registering `PHOT_FLUXFRAC` in
`sextractor.py::_SE_config` is only needed for a non-0.5 fraction (the default is
0.5, which is what we want). If the deployed core lacks this registration the
controller detects the missing `FLUX_RADIUS` column and falls back to FWHM.

### 3.1a Extraction backend: move from SExtractor to SEP

Today extraction runs the external **SExtractor** binary: `Image.extract()`
(`chimera/util/image.py`) wraps `chimera/util/sextractor.py`, which discovers the
`source-extractor` binary by grepping its version string, writes
`.param`/`.config`/`.conv`/`.nnw` temp files, `os.system`'s the process, and
parses the text catalog back — **once per call**. Autofocus calls `extract()`
many times per run (per position × per frame), so that round-trip is pure
overhead.

Recommend switching the backend to **SEP** ([Source Extraction and
Photometry](https://github.com/kbarbary/sep)), which packages SExtractor's own C
core (background, thresholded detection, deblend, Kron/flux-radius photometry,
windowed centroids) as an in-process library over numpy arrays. Why it fits this
plan specifically:

- **HFD for free.** `sep.flux_radius(data, x, y, rmax, 0.5)` returns the
  half-flux radius directly — exactly §3.1's metric, with no `.param` plumbing
  and no `PHOT_FLUXFRAC` core patch.
- **In-process numpy.** No temp-file / `os.system` round-trip per call (real
  latency + filesystem-contention win given how often we extract), and the
  sigma-clipped ensemble stats of §3.2 become plain numpy on the returned
  structured array.
- **Kills the fragile binary dependency.** No PATH discovery, no
  `"SExtractor" vs "Source Extractor"` version-string parsing, no
  `source-extractor` system package on every host — pure `uv`/pip wheels, matching
  the plugin-modernization ethos, and deterministic in CI (feed a numpy array, no
  binary needed).

Caveats, to scope it correctly:

- **No NNW star/galaxy classifier** (`CLASS_STAR`) — autofocus doesn't use it.
  Shape cuts come from second moments (`a`, `b` → ellipticity;
  `FWHM ≈ 2.355·√(a·b)`); flags/saturation/edge you supply.
- **You own the background.** One `sep.Background` call (SExtractor did this
  internally anyway), then `sep.extract` on the back-subtracted data.
- **Byte order.** FITS is big-endian; SEP wants native
  (`data = data.byteswap().view(data.dtype.newbyteorder())`).
- **API contract.** `Image.extract()` returns SExtractor-keyed dicts
  (`FWHM_IMAGE`, `FLUX_BEST`, `FLAGS`, …) that **autoalign, qc, and the `focus`
  CLI** also depend on. So implement SEP as a **backend behind `Image.extract()`**
  with a key-compat mapping (or a `backend=` switch) — not a rip-and-replace — and
  **validate SEP vs SExtractor on the same frames** before flipping the default.
- On py3.13 / numpy 2.x use the maintained **`sep-pjw`** fork, not the dormant
  original `sep`.

This is a **core** change (`chimera/util`), shared by three other plugins, so it
can proceed as its own track. Autofocus only needs `extract()` to return HFD and
clean shape/flag columns; whether that comes from SEP or SExtractor is behind the
same interface. Sequencing: land the SEP backend + compat shim first (Phase 0),
then the autofocus phases below consume it. If the backend swap slips, the
SExtractor `FLUX_RADIUS` path in §3.1 is the fallback and nothing here blocks.

### 3.2 Per-position statistic: robust ensemble over many stars

Replace `_find_brighter_star` (single max-flux star) with an **ensemble
estimator** over the N best stars in the field:

1. Select candidates with `FLAGS == 0` (unsaturated, unblended, untruncated),
   drop sources near the frame/window border, and apply an ellipticity cut
   (`ELLIPTICITY < ~0.3`) to reject trails, doubles, and edge coma.
2. Keep the brightest `n_stars` (config, default ~15) that survive.
3. Compute a **sigma-clipped median** of their HFD and the **median absolute
   deviation** as the per-point uncertainty.

Averaging over many stars beats down the seeing fluctuation as ~`1/sqrt(N)` and
removes the dependence on one possibly-saturated star. The MAD gives us a real
per-point error bar to weight the fit (§3.4) and to detect useless frames (huge
scatter → discard the point).

This is the single biggest resilience win and should be implemented first.

### 3.3 Optional per-position frame averaging

Seeing decorrelates on ~second timescales. Add `frames_per_point` (default 1,
so behaviour is unchanged): take that many exposures at each position and use the
median of the per-frame ensemble HFDs. Even 2–3 frames materially reduce
point-to-point scatter when the ensemble alone isn't enough. Longer per-frame
`exptime` helps similarly by time-averaging the atmosphere within one exposure;
document that operators should prefer longer exposures in bad seeing.

### 3.4 Fit: robust V-curve / hyperbola, not a bare parabola

Fit the ensemble HFD vs position with a model that respects the physics:

- **Primary — two-line V-curve (FocusMax-style).** Fit a straight line to each
  well-defocused wing (left and right of the minimum) and take **best focus =
  intersection of the two lines**. The intercept is driven by the linear wings,
  which are bright, high-S/N, and *insensitive to the seeing floor*, so the poorly
  determined near-focus points can't drag the answer. The two slopes should be
  near-equal and opposite; their ratio is a built-in quality check.
- **Alternative — hyperbola fit** `HFD(x) = sqrt(a²(x − x0)² + b²)`, where `x0`
  is best focus and `b` absorbs the seeing/diffraction floor as an explicit
  parameter. This is the smooth version of the V and gives `x0` directly with an
  error estimate. Use weights `1/σ²` from §3.2.
- **Fallback — the existing parabola**, but only fitted to the innermost points
  around the current minimum (where a parabola is a fair local approximation),
  and only after the wings have brought us close. Keep it available via config so
  nothing regresses.

Recommended default: V-curve to locate focus, with the hyperbola as the
`fit_method` alternative and parabola retained for compatibility.

### 3.5 Adaptive, coarse-to-fine sampling

Make the sweep react to conditions instead of trusting a static grid:

1. **Coarse pass** across a *wide* throw — wide enough that the edge HFD is a
   large multiple (≥ 3×) of the near-focus HFD, so the wings are firmly in the
   linear regime and dominate the seeing floor. Bracket the minimum and estimate
   the V slope.
2. **Refine pass** with finer steps concentrated around the bracketed minimum
   (or extend the throw if the minimum wasn't bracketed / a wing is missing).

Keep `start/end/step` as the coarse-pass defaults so existing configs still work;
adaptivity kicks in via a config flag.

### 3.6 Quality gates and fail-safe

Before moving the focuser, require the fit to pass:

- minimum is a **minimum** (V slopes opposite sign / hyperbola `a > 0`);
- best focus lies **inside** the sampled range (no extrapolation);
- fit RMS / reduced-χ² below threshold, and enough valid points survived
  (`>= min_points`);
- for the V-curve, the two wing slopes agree within tolerance.

On failure: **return the focuser to its initial position** (as today) and raise
`FocusNotFoundException` with the diagnostic. Never slew to an out-of-range or
maximum "vertex." Failing on the first try is deliberate — the operator picks
the range, so a bad one should be reported, not worked around. The widening
retry (`retry_widen`) is off by default: it swept past the commanded range and
is not clamped to the focuser limits.
Replace the `abs(FWHM - 4.18) <= 0.02` magic-number hack with proper
`FLAGS`/S-N/HFD-validity rejection.

### 3.6a Why the gates are shaped this way

Measured on opd-40 during commissioning; the numbers are why the defaults
sit where they do.

**Detection artefacts, two populations.** A 60 s HBETA frame yielded ~16500
detections of which ~99.4% were hot pixels and cosmic rays: narrower than any
real star, round, `FLAGS == 0`, at a constant HFD of 0.83 px. Some were
brighter than the real stars, so a brightest-N pick returned them and three
sweep positions in a row reported HFD 0.828 (2026-07-22 03:54). A second
population survives the size cut — faint noise clumps just above threshold,
HFD 2-3 px at SNR ~16 against SNR ~100-150 for real stars in the same frame;
without an SNR floor three positions reported ~2.2 px (2026-07-22 04:17).
Hence `min_hfd`, `border_reject` and `min_snr`, the last ignored when the
core cannot supply `SNR_WIN`.

**The RMS gate is sigma-weighted** so it judges the fit the way the fit was
made. With uniform sigmas it equals the plain RMS; with mixed sigmas an
unweighted gate contradicts the fit. On 2026-07-28 the fit correctly
down-weighted two low-confidence wing points (sigma 2.5/3.7 px) and an
unweighted gate then failed the run on account of them — RMS 5.74 against a
weighted 0.69.

**Outliers are found by leave-one-out, not by their own residual.** A
weighted fit is *pulled toward* a confident outlier: on 2026-07-28 eight of
nine points formed a textbook V and one spike at 25900 (HFD 20.1 between
neighbours at 14.0/15.0) had the tightest sigma of the sweep, so the curve
bent up to meet it and the largest residual landed on an innocent endpoint.
Refitting without each point in turn and dropping the one whose removal
actually fixes the fit finds the real culprit. The dropped point must then
sit `outlier_min_sigma` from the refit model, so a night that is bad
everywhere still fails — which is what the gates are for.

A known limit of that budget: `max_outlier_points` defaults to 1, so a sweep
with *two* bad points fails even though either alone would be recovered.

**The outlier test needs a model-form floor.** The per-point sigma is the
ensemble MAD — on a dense field ~0.15-0.25 px over 10-15 stars. But a hyperbola
is only an approximate model of HFD-vs-defocus (the wings are linear cones, not
a hyperbola), so residuals are dominated by ~1 px of *model-form* error, not
measurement noise. Dividing ~1 px by ~0.2 px reads as 5-8 sigma at several
points and rejects a clean sweep: 2026-08-01 19:05 fit at wRMS 1.01 px (a
textbook V, vertex well inside range) failed with three points >=5 sigma
(26100/26900/27100 at 6.5/8.2/5.8), none of them actually bad and no single
one droppable. The `outlier_min_sigma` test therefore runs against
`sqrt(sigma**2 + model_floor_px**2)`, not sigma alone. At the 0.5 px default
that run passes (max 3.3 sigma) while the 2026-07-28 spike (HFD 20.1 between
14.0/15.0, tightest sigma of the sweep) still fails at 7.8 sigma and is dropped
by leave-one-out. The floor applies to the outlier gate only; the weighted RMS
gate is unchanged.

### 3.7 Richer return value and logging

Return the fit quality alongside the position so callers (robobs, supervisor) can
decide whether to trust it: `n_stars`, per-point scatter, fit RMS, wing-slope
ratio, method used, and whether a fallback fired. Extend the plot/`.dat` log with
error bars and both wing fits. Keep the `step_complete` event and its
`(position, star, frame)` payload; `star` becomes the ensemble summary dict (with
the brightest star still included for continuity).

## 4. Config additions (defaults preserve current behaviour)

| key | default | meaning |
|-----|---------|---------|
| `focus_metric` | `"hfd"` | `"hfd"` or `"fwhm"` (legacy) |
| `n_stars` | `15` | max stars in the ensemble per point |
| `min_stars` | `3` | below this, the point is invalid |
| `ellipticity_max` | `0.3` | shape cut |
| `border_reject` | `32` px | drop sources this close to the edge/window |
| `frames_per_point` | `1` | exposures averaged per position (1 = today) |
| `fit_method` | `"vcurve"` | `"vcurve"`, `"hyperbola"`, or `"parabola"` |
| `adaptive` | `False` | enable coarse→fine sampling |
| `throw_factor` | `3.0` | target edge-HFD / focus-HFD ratio for adaptive throw |
| `min_points` | `5` | valid points required to accept a fit |
| `max_fit_rms` | tuned | reject fits worse than this |
| `retry_widen` | `False` | one auto-retry with a wider throw on gate failure |

`focus_metric="fwhm"` + `fit_method="parabola"` + `adaptive=False` +
`frames_per_point=1` reproduces today's algorithm exactly.

## 5. Implementation phases

Each phase is independently shippable and testable against the existing `debug`
image-replay mode.

- **Phase 0 — instrumentation (+ optional SEP backend, §3.1a).** Add
  `FLUX_RADIUS`, `ELLIPTICITY`, `SNR_WIN` to `_find_stars`' `PARAMETERS_LIST`; log
  HFD next to FWHM for every star. No behaviour change. Lets us replay archived
  runs and confirm HFD scatter < FWHM scatter before switching. In parallel (or as
  a prerequisite, on its own core track), land the SEP extraction backend behind
  `Image.extract()` with a key-compat shim and validate it against SExtractor on
  the same frames; autofocus is backend-agnostic either way.
- **Phase 1 — ensemble metric.** Add `_measure_point()` returning
  `(median_hfd, sigma, n_stars)` from the sigma-clipped, flag/shape/border-filtered
  ensemble. Fit the same parabola to HFD-vs-position first (isolates the metric
  change from the fit change). Remove the 4.18 hack.
- **Phase 2 — robust fit + gates.** Add the V-curve (and hyperbola) fitters,
  inverse-variance weighting, the quality gates, and fail-safe/return-to-initial
  behaviour. Enrich the return dict and plot.
- **Phase 3 — frame averaging + adaptivity.** `frames_per_point`, then the
  coarse→fine adaptive sweep and `retry_widen`.

## 6. Validation

- **Backend parity (if adopting SEP, §3.1a):** run SEP and SExtractor on the same
  archived frames and check that flux, position, HFD, and shape agree within
  tolerance (and that flag/saturation handling matches) before making SEP the
  default.
- **Replay:** run the existing `debug` mode over archived focus sequences from
  good and poor nights; confirm HFD curves are smoother (lower point-to-point
  scatter) and that V-curve vertices are more repeatable than parabola vertices.
- **Synthetic:** generate defocus sequences with an injected seeing floor and
  per-frame FWHM jitter; verify the estimator's vertex scatter improves as
  `~1/sqrt(n_stars · frames_per_point)` and that the gates catch degenerate cases
  (no bracket, single wing, saturated star).
- **On-sky:** back-to-back focus runs on a > 2″ night; measure the spread of best
  focus across repeats (old vs new) and the resulting delivered image quality.

## 7. Key references / prior art

- Half-Flux Diameter and the V-curve two-line method: FocusMax (Weber & Brady);
  the same approach is used by N.I.N.A. and many ASCOM autofocus routines.
- Hyperbola focus model with a floor term `b`: common in robotic-telescope
  autofocus (e.g. LCOGT/BANZAI-style focus analysis).
- SExtractor `FLUX_RADIUS` at `PHOT_FLUXFRAC = 0.5` as the half-flux radius:
  SExtractor manual (Bertin & Arnouts).

## 8. Summary

The resilience gap under > 2″ seeing is not in the fit tuning — it's that we
measure **one seeing-dominated star, once, per point** and fit a **parabola that
trusts the seeing-limited bottom of the curve**. The fix is to measure a
**robust ensemble of stars** (optionally over several frames) in a **seeing-
insensitive metric (HFD)**, fit the **linear wings** to locate focus, and **gate
+ fail safe** on the result. Ordered by impact: ensemble metric (§3.2) → HFD
(§3.1) → V-curve fit + gates (§3.4, §3.6) → frame averaging & adaptivity
(§3.3, §3.5).

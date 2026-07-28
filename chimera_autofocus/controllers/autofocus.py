import logging
import os
import threading
import time

import numpy as np
import yaml

from chimera.controllers.imageserver.imagerequest import ImageRequest
from chimera.controllers.imageserver.util import get_image_server
from chimera.core.chimeraobject import ChimeraObject
from chimera.core.constants import SYSTEM_CONFIG_DIRECTORY
from chimera.core.exceptions import ChimeraException, ClassLoaderException
from chimera.interfaces.autofocus import Autofocus as IAutofocus
from chimera.interfaces.autofocus import (
    FocusNotFoundException,
    StarNotFoundException,
)
from chimera.interfaces.focuser import InvalidFocusPositionException
from chimera.util.image import Image, ImageUtil
from chimera.util.output import green, red

try:
    from chimera.interfaces.autofocus import AutofocusRunningException
except ImportError:  # cores without the concurrency-guard exception

    class AutofocusRunningException(ChimeraException):
        pass


try:
    from chimera.util.sexcatalog import WrongSExtractorfileError
except ImportError:  # pragma: no cover - very old cores
    WrongSExtractorfileError = Exception

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot = True
except (ImportError, RuntimeError, ClassLoaderException):
    plot = False


def _robust_stats(values, sigma_clip=3.0, iters=3):
    """Sigma-clipped median and MAD-derived sigma of an array.

    Returns (median, sigma, n_used). Iterates a MAD sigma-clip so a few
    contaminants (cosmic rays, doubles, one saturated star) cannot drag the
    per-position estimate. This is what makes the metric resilient to the
    star-to-star and frame-to-frame scatter that poor seeing injects.
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    if v.size == 0:
        return float("nan"), float("nan"), 0

    for _ in range(iters):
        if v.size < 3:
            break
        med = np.median(v)
        mad = 1.4826 * np.median(np.abs(v - med))
        if mad == 0:
            break
        keep = np.abs(v - med) <= sigma_clip * mad
        if keep.all():
            break
        v = v[keep]

    med = float(np.median(v))
    mad = float(1.4826 * np.median(np.abs(v - med))) if v.size else float("nan")
    # floor so a single-star / zero-scatter point still gets a finite weight
    sigma = mad if (np.isfinite(mad) and mad > 1e-3) else 0.05 * med
    return med, sigma, int(v.size)


class FocusResult:
    """Outcome of fitting a focus curve, independent of the fit model.

    Holds the sampled points, the fitted model evaluated on a dense grid (for
    plotting), the estimated best focus, a goodness-of-fit RMS and the
    pass/fail verdict of the quality gates.
    """

    def __init__(self, method):
        self.method = method
        self.temperature = None
        self.minmax = None

        # sampled data
        self.position = None  # np.array of focus positions
        self.metric = None  # np.array of ensemble metric (FWHM or HFD)
        self.sigma = None  # np.array of per-point uncertainty
        self.nstars = None  # np.array of star count per point

        # points dropped as outliers before the accepted fit (for plotting)
        self.rejected_position = None
        self.rejected_metric = None

        # model (dense, for plotting) and result
        self.model_x = None
        self.model_y = None
        self.model_at = None  # model evaluated at the sampled positions
        self.best_position = float("nan")
        self.best_metric = float("nan")
        self.rms = float("inf")  # unweighted, for reporting
        self.wrms = float("inf")  # sigma-weighted, what the RMS gate tests
        self.params = {}

        # gate verdict
        self.ok = False
        self.reason = ""

    def __bool__(self):
        return self.ok

    def plot(self, filename, metric_name="metric"):
        global plot
        if not plot:
            return

        plt.figure(1)
        plt.clf()
        if self.sigma is not None:
            plt.errorbar(
                self.position,
                self.metric,
                yerr=self.sigma,
                fmt="ro",
                ecolor="0.6",
                capsize=2,
                label="data",
            )
        else:
            plt.plot(self.position, self.metric, "ro", label="data")

        if self.rejected_position is not None:
            plt.plot(
                self.rejected_position,
                self.rejected_metric,
                "x",
                color="0.4",
                markersize=9,
                label="rejected outlier",
            )

        if self.model_x is not None:
            plt.plot(self.model_x, self.model_y, "b--", label=f"fit ({self.method})")

        if np.isfinite(self.best_position):
            plt.plot(
                [self.best_position],
                [self.best_metric],
                "bD",
                label="best focus",
            )

        if self.minmax:
            plt.ylim(*self.minmax)

        plt.title(f"Focus ({self.method}) {'OK' if self.ok else 'REJECTED'}")
        plt.xlabel("Focus position")
        plt.ylabel(f"{metric_name} (pixel)")
        plt.legend(loc="best", fontsize="small")
        plt.savefig(filename)
        plt.close(1)

    def log(self, filename):
        with open(filename, "w") as log:
            print("#", time.strftime("%c"), file=log)
            print(f"# method: {self.method}", file=log)
            print(f"# params: {self.params}", file=log)
            print(
                f"# best focus position: {self.best_position:.3f} "
                f"(metric {self.best_metric:.3f})",
                file=log,
            )
            print(f"# fit RMS: {self.rms:.4f} (weighted {self.wrms:.4f})", file=log)
            print(f"# gate: {'OK' if self.ok else 'REJECTED'} ({self.reason})", file=log)
            if self.rejected_position is not None:
                dropped = ", ".join(
                    f"{p:.0f} ({m:.2f})"
                    for p, m in zip(self.rejected_position, self.rejected_metric)
                )
                print(f"# rejected outliers: {dropped}", file=log)
            if self.minmax:
                print(f"# minmax filtering: {self.minmax}", file=log)
            if self.temperature is not None:
                print(f"# focuser temperature: {self.temperature:.3f}", file=log)
            print("# position metric sigma nstars", file=log)
            for i in range(len(self.position)):
                sig = self.sigma[i] if self.sigma is not None else float("nan")
                n = int(self.nstars[i]) if self.nstars is not None else 0
                print(f"{self.position[i]} {self.metric[i]:.4f} {sig:.4f} {n}", file=log)


#
# Fitters. Each takes (x, y, sigma) and returns a partially-filled FocusResult
# with best_position, best_metric, model curve, rms and a shape-validity flag in
# params["valid_shape"]. Common gates (range, rms, point count) are applied by
# the controller so every method is held to the same bar.
#


def _dense_grid(x):
    return np.linspace(float(np.min(x)), float(np.max(x)), 200)


def fit_parabola(x, y, sigma):
    """Legacy model: parabola through the metric points."""
    res = FocusResult("parabola")
    w = 1.0 / np.clip(sigma, 1e-3, None)
    a, b, c = np.polyfit(x, y, 2, w=w)
    res.params = {"a": float(a), "b": float(b), "c": float(c)}
    res.params["valid_shape"] = bool(a > 0)

    res.best_position = float(-b / (2 * a)) if a != 0 else float("nan")
    res.best_metric = float(np.polyval([a, b, c], res.best_position))
    res.model_x = _dense_grid(x)
    res.model_y = np.polyval([a, b, c], res.model_x)
    res.model_at = np.polyval([a, b, c], x)
    res.rms = float(np.sqrt(np.mean((res.model_at - y) ** 2)))
    return res


def fit_hyperbola(x, y, sigma):
    """HFD/FWHM vs defocus is a hyperbola: y**2 is a parabola in x.

    Fitting the parabola to y**2 linearizes the well-defocused wings (where the
    curve is a straight V) and lets the floor term absorb the seeing, so the
    vertex is far less sensitive to the poorly-constrained bottom than a plain
    parabola on y.
    """
    res = FocusResult("hyperbola")
    y2 = y**2
    # sigma(y**2) = 2 y sigma_y ; weight residuals of y**2 accordingly
    w = 1.0 / np.clip(2.0 * y * sigma, 1e-3, None)
    p, q, r = np.polyfit(x, y2, 2, w=w)
    res.params = {"p": float(p), "q": float(q), "r": float(r)}
    res.params["valid_shape"] = bool(p > 0)

    res.best_position = float(-q / (2 * p)) if p != 0 else float("nan")
    floor2 = r - q**2 / (4 * p) if p != 0 else float("nan")
    res.best_metric = float(np.sqrt(floor2)) if floor2 > 0 else float("nan")

    res.model_x = _dense_grid(x)
    model_y2 = np.polyval([p, q, r], res.model_x)
    res.model_y = np.sqrt(np.clip(model_y2, 0, None))
    res.model_at = np.sqrt(np.clip(np.polyval([p, q, r], x), 0, None))
    res.rms = float(np.sqrt(np.mean((res.model_at - y) ** 2)))
    return res


def fit_vcurve(x, y, sigma):
    """Two-line V-curve: best focus is where the linear wings intersect.

    The intercept is set by the bright, high-SNR defocused wings and is immune
    to the seeing floor at the bottom of the curve. Needs the minimum to be
    bracketed with >= 2 points on each side.
    """
    res = FocusResult("vcurve")
    order = np.argsort(x)
    x = np.asarray(x)[order]
    y = np.asarray(y)[order]

    imin = int(np.argmin(y))
    left = slice(0, imin + 1)
    right = slice(imin, len(x))

    if (imin + 1) < 2 or (len(x) - imin) < 2:
        res.params = {"valid_shape": False}
        res.reason = "minimum not bracketed by >=2 points per wing"
        res.model_x = _dense_grid(x)
        res.model_y = np.full_like(res.model_x, np.median(y))
        return res

    m1, b1 = np.polyfit(x[left], y[left], 1)
    m2, b2 = np.polyfit(x[right], y[right], 1)

    res.params = {
        "m_left": float(m1),
        "b_left": float(b1),
        "m_right": float(m2),
        "b_right": float(b2),
    }
    # a real V has a descending left wing and an ascending right wing
    valid = (m1 < 0) and (m2 > 0)
    res.params["valid_shape"] = bool(valid)

    if m1 != m2:
        xstar = (b2 - b1) / (m1 - m2)
    else:
        xstar = float("nan")
    res.best_position = float(xstar)
    res.best_metric = float(m1 * xstar + b1) if np.isfinite(xstar) else float("nan")

    res.model_x = _dense_grid(x)
    res.model_y = np.where(
        res.model_x <= xstar, m1 * res.model_x + b1, m2 * res.model_x + b2
    )
    res.model_at = np.where(x <= xstar, m1 * x + b1, m2 * x + b2)
    res.rms = float(np.sqrt(np.mean((res.model_at - y) ** 2)))
    return res


_FITTERS = {
    "parabola": fit_parabola,
    "hyperbola": fit_hyperbola,
    "vcurve": fit_vcurve,
}


class AutofocusAborted(ChimeraException):
    """Raised inside a focus() run when stop() was requested."""


class Autofocus(ChimeraObject, IAutofocus):
    """
    Auto focuser
    ============

    Characterises the system by fitting a focus curve of a star-image size
    metric versus focuser position and leaving the focuser at the minimum.

    Resilient variant for poor / variable seeing (see
    docs/plans/robust-focus-poor-seeing.md):

    - metric is a robust, sigma-clipped ensemble over the N best stars in the
      field (``n_stars``) rather than a single star, optionally averaged over
      ``frames_per_point`` exposures, which beats down atmospheric scatter;
    - the metric is Half-Flux Diameter by default (``focus_metric``), which
      stays near-linear in defocus and less seeing-sensitive than FWHM;
    - the curve is fit with a hyperbola / V-curve / parabola (``fit_method``)
      whose estimate is driven by the well-behaved wings, then gated on shape,
      range, point count and RMS before the focuser is moved. On a failed gate
      it returns to the initial position (optionally retrying with a wider
      throw) instead of slewing to a garbage vertex.

    Setting ``focus_metric="fwhm"``, ``fit_method="parabola"``, ``n_stars=1``
    and ``frames_per_point=1`` reproduces the legacy single-star behaviour.
    """

    __config__ = {
        # metric
        "focus_metric": "hfd",  # "hfd" | "fwhm"
        "n_stars": 15,  # max stars in the per-point ensemble
        "min_stars": 3,  # below this a point is invalid
        "ellipticity_max": 0.4,  # shape cut (reject trails/doubles/edge coma)
        "border_reject": 32,  # drop stars this close to the frame edge [px]
        # Hot pixels and cosmic rays are narrower than any real star, are round,
        # and pass FLAGS==0. A 60 s HBETA frame gave ~16500 detections of which
        # ~99.4% were these, at a constant HFD of 0.83 px; some are brighter
        # than the real stars, so the brightest-N pick returned them and three
        # positions in a row reported HFD=0.828 (opd-40, 2026-07-22 03:54).
        "min_star_size": 2.0,  # reject sources smaller than this [px]
        # A second artefact population survives the size cut: faint noise clumps
        # just above the detection threshold, HFD 2-3 px at SNR ~16, versus
        # SNR ~100-150 for real stars in the same frame. Without this the
        # brightest-N pick returned them and three positions reported ~2.2 px
        # (opd-40, 2026-07-22 04:17). Ignored if the core cannot supply SNR_WIN.
        "min_snr": 30.0,  # reject sources below this SNR_WIN
        "sigma_clip": 3.0,  # ensemble sigma-clip threshold
        "frames_per_point": 1,  # exposures averaged per focus position
        # fit + gates
        "fit_method": "hyperbola",  # "hyperbola" | "vcurve" | "parabola"
        "min_points": 5,  # valid points required to accept a fit
        # The RMS gate is sigma-WEIGHTED (identical to plain RMS when the
        # per-point uncertainties are uniform): a point the sweep itself
        # measured as uncertain cannot fail an otherwise consistent fit.
        "max_fit_rms": 3.0,  # reject fits worse than this [px, weighted]
        # A point sitting this many of its own sigma from the curve fails
        # the fit ("confident outlier"): the weighted fit chases it, so it
        # drags the vertex without moving the RMS much. One seeing burst
        # like this failed an otherwise clean 9-point V on opd-40 2026-07-28
        # (lna40 issue 49).
        "outlier_min_sigma": 5.0,
        # ...and up to this many such points are then dropped by
        # leave-one-out refits before giving up (0 disables). Every refit
        # passes the full gate set and min_points bounds the surviving set.
        "max_outlier_points": 1,
        # Off by default: the retry swept beyond the commanded range (26000-27000
        # became 25500-27500 on opd-40, 2026-07-22) and is not clamped to the
        # focuser limits. Fail the run instead and let the caller pick a range.
        "retry_widen": False,  # one auto-retry with a wider throw on gate fail
    }

    def __init__(self):
        ChimeraObject.__init__(self)

        self.image_request = None
        self.filter = None

        self.current_run = None

        self.best_fit = None

        self._debugging = False
        self._debug_images = []
        self._debug_image = 0

        self._log_handler = None

        # set True once we learn the deployed core parser can't read
        # FLUX_RADIUS/SNR_WIN, forcing the FWHM metric on the legacy param list
        self._force_fwhm = False

        # set by a concurrent stop(), polled by the focus() loop
        self._abort = threading.Event()
        self._initial_position = None

        # held for the duration of a run; taken non-blocking so a second
        # caller is refused instead of queueing up behind the first
        self._run_lock = threading.Lock()

    def get_cam(self):
        return self.get_proxy(self["camera"])

    def get_filter(self):
        return self.get_proxy(self["filterwheel"])

    def get_focuser(self):
        return self.get_proxy(self["focuser"])

    def _get_id(self):
        return "autofocus-{}".format(time.strftime("%Y%m%d-%H%M%S"))

    def _open_logger(self):
        if self._log_handler:
            self._close_logger()

        self._log_handler = logging.FileHandler(
            os.path.join(SYSTEM_CONFIG_DIRECTORY, self.current_run, "autofocus.log")
        )
        self._log_handler.setFormatter(logging.Formatter(fmt="%(message)s"))
        self._log_handler.setLevel(logging.DEBUG)
        self.log.addHandler(self._log_handler)

    def _close_logger(self):
        if self._log_handler:
            self.log.removeHandler(self._log_handler)
            self._log_handler.close()

    @property
    def _use_hfd(self):
        return self["focus_metric"] == "hfd" and not self._force_fwhm

    @property
    def _metric_name(self):
        return "HFD" if self._use_hfd else "FWHM"

    # NOT @lock'd: @lock would queue a second caller and then let it run,
    # so concurrent requests ended up driving the focuser one after another.
    # _run_lock is taken without blocking instead, and a second run is
    # refused outright (see _run_lock in __init__).
    def focus(
        self,
        filter=None,
        exptime=None,
        binning=None,
        window=None,
        start=2000,
        end=6000,
        step=500,
        minmax=(0, 30),
        debug=False,
    ):
        if not self._run_lock.acquire(blocking=False):
            raise AutofocusRunningException(
                "An autofocus run is already in progress; refusing to start a "
                "second one. Call stop() to cancel the running one first."
            )
        try:
            return self._focus(
                filter=filter,
                exptime=exptime,
                binning=binning,
                window=window,
                start=start,
                end=end,
                step=step,
                minmax=minmax,
                debug=debug,
            )
        finally:
            self._run_lock.release()

    def _focus(
        self,
        filter=None,
        exptime=None,
        binning=None,
        window=None,
        start=2000,
        end=6000,
        step=500,
        minmax=(0, 30),
        debug=False,
    ):
        self._debugging = debug
        self._force_fwhm = False
        self._abort.clear()
        # remember where we started so stop() (or any failure) can restore it
        self._initial_position = self.get_focuser().get_position()

        self.current_run = self._get_id()

        if not os.path.exists(os.path.join(SYSTEM_CONFIG_DIRECTORY, self.current_run)):
            os.mkdir(os.path.join(SYSTEM_CONFIG_DIRECTORY, self.current_run))

        self._open_logger()

        if debug:
            debug_file = open(os.path.join(debug, "autofocus.debug"))
            debug_data = yaml.load(debug_file.read())

            start = debug_data["start"]
            end = debug_data["end"]
            step = debug_data["step"]

            debug_file.close()

        # plain ints, not np.int64: these go over the bus to focuser.move_to()
        # and msgspec cannot serialize numpy scalars
        positions = [int(p) for p in np.arange(start, end + 1, step)]

        if not debug:
            # save parameter to ease a debug run later
            debug_data = dict(id=self.current_run, start=start, end=end, step=step)
            try:
                debug_file = open(
                    os.path.join(
                        SYSTEM_CONFIG_DIRECTORY, self.current_run, "autofocus.debug"
                    ),
                    "w",
                )
                debug_file.write(yaml.dump(debug_data))
                debug_file.close()
            except OSError:
                self.log.warning(
                    "Cannot save debug information. Debug will be a little harder later."
                )

        self.log.debug("=" * 40)
        self.log.debug("[{}] Starting autofocus run.".format(time.strftime("%c")))
        self.log.debug("=" * 40)
        self.log.debug(
            f"Focus range: start={start} end={end} step={step} points={len(positions)}"
        )
        self.log.debug(
            f"Metric={self._metric_name} fit={self['fit_method']} "
            f"n_stars={self['n_stars']} frames_per_point={self['frames_per_point']}"
        )

        # images for debug mode
        if debug:
            self._debug_images = [
                f"{debug}/focus-{i:04d}.fits" for i in range(1, len(positions) + 2)
            ]

        self.image_request = ImageRequest()
        self.image_request["exptime"] = exptime or 10
        self.image_request["frames"] = 1
        self.image_request["shutter"] = "OPEN"

        if filter:
            self.filter = filter
            self.log.debug(f"Using filter {self.filter}.")
        else:
            self.filter = False
            self.log.debug("Using current filter.")

        if binning:
            self.image_request["binning"] = binning

        if window:
            self.image_request["window"] = window

        # 1. Find best star to focus on this field

        try:
            self._check_abort()
            star_found = self._find_best_star_to_focus(
                self._take_image_and_resolve_stars()
            )

            if not star_found:
                tries = 0

                while not star_found and tries < self["max_tries"]:
                    self._check_abort()
                    star_found = self._find_best_star_to_focus(
                        self._take_image_and_resolve_stars()
                    )
                    tries += 1

                if not star_found:
                    raise StarNotFoundException(
                        f"Couldn't find a suitable star to focus on. Giving up after {tries} tries."
                    )

            fit = self._fit_focus(positions, minmax)

            # one auto-retry with a wider throw when the fit is not trustworthy
            if not fit.ok and self["retry_widen"]:
                span = max(end - start, step)
                wide_start = int(start - span // 2)
                wide_end = int(end + span // 2)
                wide = [int(p) for p in np.arange(wide_start, wide_end + 1, step)]
                self.log.warning(
                    f"Fit rejected ({fit.reason}); retrying with wider throw "
                    f"[{wide_start}, {wide_end}]."
                )
                fit = self._fit_focus(wide, minmax)

            if not fit.ok:
                focuser = self.get_focuser()
                raise FocusNotFoundException(
                    f"Could not find a trustworthy focus: {fit.reason}. "
                    f"Leaving focuser at {focuser.get_position():04d}."
                )

            if not self.best_fit or fit.rms < self.best_fit.rms:
                self.best_fit = fit

            result = {
                "current_run": self.current_run,
                "method": fit.method,
                "best": int(round(fit.best_position)),
                "best_metric": float(fit.best_metric),
                "metric": self._metric_name,
                "rms": float(fit.rms),
                "n_points": int(len(fit.position)),
            }
            result.update({k: v for k, v in fit.params.items() if k != "valid_shape"})
            return result

        except AutofocusAborted:
            back = self._initial_position
            self.log.warning(
                f"Autofocus aborted by stop(); returning focuser to {back:04d}."
            )
            try:
                self.get_focuser().move_to(int(back))
            except Exception:
                self.log.exception("Failed to restore focuser to initial position.")
            raise FocusNotFoundException(
                f"Autofocus aborted by user. Focuser returned to {back:04d}."
            )

        finally:
            # reset debug counter
            self._debug_image = 0

    def stop(self):
        if not self._abort.is_set():
            self.log.info("stop() requested: aborting focus sequence.")
        self._abort.set()

        # Cut a running exposure short so the loop reaches its next abort
        # check. Fire-and-forget: this reaches the camera over a proxy and
        # callers (the scheduler's abort path, the CLI's Ctrl-C handler) are
        # aborting other instruments too, so stop() must not block on it.
        threading.Thread(
            target=self._abort_exposure, name="autofocus-abort", daemon=True
        ).start()

    # the scheduler aborts actions via abort(); see IAutofocus.abort
    abort = stop

    def _abort_exposure(self):
        try:
            self.get_cam().abort_exposure(readout=False)
        except Exception as e:
            self.log.debug(f"Could not abort exposure while stopping: {e}")

    def _check_abort(self):
        if self._abort.is_set():
            raise AutofocusAborted()

    def _fit_focus(self, positions, minmax=None):
        focuser = self.get_focuser()
        initial_position = focuser.get_position()

        self.log.debug(f"Initial focus position: {initial_position:04d}")

        metric = []
        sigma = []
        nstars = []
        valid_positions = []

        for position in positions:
            self._check_abort()
            self.log.debug(f"Moving focuser to {int(position)}")
            focuser.move_to(position)

            try:
                med, sig, n, star, frame_path = self._measure_position(position, minmax)
            except Exception:
                self._check_abort()  # a stop()-aborted exposure surfaces as an error
                raise
            self._check_abort()

            if star is not None and med is not None:
                metric.append(med)
                sigma.append(sig)
                nstars.append(n)
                valid_positions.append(position)

            self.step_complete(int(position), star or {}, frame_path)

        if len(valid_positions) < self["min_points"]:
            focuser.move_to(initial_position)
            raise FocusNotFoundException(
                f"Only {len(valid_positions)} valid points (< min_points="
                f"{self['min_points']}). Leaving focuser at {initial_position:04d}."
            )

        try:
            temp = focuser.get_temperature()
        except Exception:
            temp = None

        fit = self._run_fit(
            np.array(valid_positions, dtype=float),
            np.array(metric, dtype=float),
            np.array(sigma, dtype=float),
            np.array(nstars, dtype=int),
            minmax=minmax,
            temperature=temp,
        )

        fit.plot(
            os.path.join(
                SYSTEM_CONFIG_DIRECTORY, self.current_run, "autofocus.plot.png"
            ),
            metric_name=self._metric_name,
        )
        fit.log(
            os.path.join(SYSTEM_CONFIG_DIRECTORY, self.current_run, "autofocus.plot.dat")
        )

        if not fit.ok:
            # do not chase an untrustworthy vertex: park at the initial position
            self.log.warning(f"Fit rejected: {fit.reason}")
            focuser.move_to(initial_position)
            return fit

        try:
            self.log.debug(
                f"Best focus position: {fit.best_position:.3f} "
                f"({self._metric_name} {fit.best_metric:.3f}, RMS {fit.rms:.3f})"
            )
            focuser.move_to(int(round(fit.best_position)))
        except InvalidFocusPositionException as e:
            focuser.move_to(initial_position)
            fit.ok = False
            fit.reason = f"focuser rejected move to {fit.best_position:.0f}: {e}"
            self.log.warning(fit.reason)

        return fit

    def _run_fit(self, position, metric, sigma, nstars, minmax=None, temperature=None):
        fitter = _FITTERS.get(self["fit_method"], fit_hyperbola)
        fit = self._gated_fit(fitter, position, metric, sigma, nstars)

        # One transient - a seeing burst, a passing wisp - should not fail a
        # sweep whose other points draw a clean curve: on opd-40 2026-07-28
        # eight of nine points formed a textbook V and one spike at 25900
        # (HFD 20.1 between neighbours at 14.0/15.0) pushed the fit RMS to
        # 5.74 and the whole run was rejected.
        #
        # The outlier is found by leave-one-out, not by its own residual: the
        # weighted fit is PULLED toward a confident outlier (that spike had
        # the tightest sigma of the sweep, so the curve bent up to meet it
        # and the blame landed on an innocent endpoint). Refit without each
        # point in turn and drop the one whose removal actually fixes the
        # fit - and only if the removed point then sits outlier_min_sigma
        # from the refit model, so a night that is bad everywhere still
        # fails, which is what the gates are for.
        dropped_p, dropped_m = [], []
        while not fit.ok and (
            len(dropped_p) < int(self["max_outlier_points"])
            and len(position) - 1 >= self["min_points"]
        ):
            best = None
            for i in range(len(position)):
                keep = np.arange(len(position)) != i
                candidate = self._gated_fit(
                    fitter, position[keep], metric[keep], sigma[keep], nstars[keep]
                )
                if not candidate.ok:
                    continue
                # how far the removed point sits from the model that the
                # others agree on (model interpolated on the dense grid)
                model_there = float(
                    np.interp(position[i], candidate.model_x, candidate.model_y)
                )
                z = abs(model_there - metric[i]) / max(float(sigma[i]), 1e-3)
                if z < float(self["outlier_min_sigma"]):
                    continue
                if best is None or candidate.wrms < best[1].wrms:
                    best = (i, candidate, z)
            if best is None:
                break
            worst, refit, z = best
            dropped_p.append(float(position[worst]))
            dropped_m.append(float(metric[worst]))
            self.log.warning(
                f"Fit failed ({fit.reason}); dropping outlier at "
                f"{position[worst]:.0f} ({self._metric_name} "
                f"{metric[worst]:.2f}, {z:.1f} sigma from the refit model) "
                f"and keeping the refit."
            )
            keep = np.arange(len(position)) != worst
            position, metric, sigma, nstars = (
                position[keep],
                metric[keep],
                sigma[keep],
                nstars[keep],
            )
            fit = refit

        if dropped_p:
            fit.rejected_position = np.array(dropped_p)
            fit.rejected_metric = np.array(dropped_m)
            fit.params["rejected_outliers"] = dropped_p

        fit.minmax = minmax
        fit.temperature = temperature
        return fit

    def _gated_fit(self, fitter, position, metric, sigma, nstars):
        fit = fitter(position, metric, sigma)

        fit.position = position
        fit.metric = metric
        fit.sigma = sigma
        fit.nstars = nstars

        # The RMS gate judges the fit the way the fit was made: weighted by
        # the per-point uncertainty the sweep measured. With uniform sigmas
        # this is identical to the plain RMS; with mixed sigmas an unweighted
        # gate contradicts the fit - on opd-40 2026-07-28 the fit correctly
        # ignored two low-confidence wing points (sigma 2.5/3.7 px) and the
        # unweighted gate then failed the run because of them (RMS 5.74
        # against a weighted 0.69).
        z = None
        if fit.model_at is not None:
            residual = fit.model_at - metric
            weight = 1.0 / np.clip(sigma, 1e-3, None) ** 2
            fit.wrms = float(np.sqrt(np.sum(weight * residual**2) / np.sum(weight)))
            z = np.abs(residual) / np.clip(sigma, 1e-3, None)

        # common quality gates, applied uniformly to every fit method
        lo, hi = float(np.min(position)), float(np.max(position))
        if not fit.params.get("valid_shape", False):
            fit.ok, fit.reason = False, "curve has no clear minimum (bad shape)"
        elif not np.isfinite(fit.best_position):
            fit.ok, fit.reason = False, "fit did not converge (non-finite vertex)"
        elif not (lo <= fit.best_position <= hi):
            fit.ok, fit.reason = (
                False,
                f"best focus {fit.best_position:.0f} outside sampled range "
                f"[{lo:.0f}, {hi:.0f}] (extrapolation)",
            )
        elif fit.wrms > self["max_fit_rms"]:
            fit.ok, fit.reason = (
                False,
                f"weighted fit RMS {fit.wrms:.2f} > max_fit_rms "
                f"{self['max_fit_rms']}",
            )
        elif z is not None and float(np.max(z)) >= float(self["outlier_min_sigma"]):
            # a point the measurement itself calls precise, sitting far from
            # the curve: the weighted fit chases it (small sigma is large
            # weight), so it can drag the vertex without moving the RMS much
            worst = int(np.argmax(z))
            fit.ok, fit.reason = (
                False,
                f"point {position[worst]:.0f} is {z[worst]:.1f} sigma from "
                f"the curve (>= outlier_min_sigma "
                f"{self['outlier_min_sigma']})",
            )
        else:
            fit.ok, fit.reason = True, "ok"

        return fit

    #
    # Per-position measurement
    #

    def _measure_position(self, position, minmax):
        """Measure the ensemble metric at the current focuser position.

        Returns (median_metric, sigma, n_stars, summary_star, last_frame_path).
        Averages over ``frames_per_point`` exposures (median of the per-frame
        ensemble medians). ``summary_star`` is the brightest accepted star,
        annotated with CHIMERA_FLAGS and the ensemble result, for the
        step_complete event and the focus CLI.
        """
        n_frames = 1 if self._debugging else max(1, int(self["frames_per_point"]))

        frame_meds = []
        best_star = None
        last_frame_path = None
        total_stars = 0

        for _ in range(n_frames):
            frame_path, frame = self._take_image()
            last_frame_path = frame_path

            catalog = self._find_stars(frame_path)
            image = Image.from_file(frame_path)
            try:
                width, height = image.width(), image.height()
            except Exception:
                width, height = None, None

            stars = self._select_stars(catalog, width, height, minmax)
            if not stars:
                continue

            values = [self._star_metric(s) for s in stars]
            med, sig, n = _robust_stats(values, sigma_clip=self["sigma_clip"])
            if n < self["min_stars"] or not np.isfinite(med):
                continue

            frame_meds.append((med, sig, n))
            total_stars = max(total_stars, n)

            brightest = max(stars, key=lambda s: s["FLUX_BEST"])
            if best_star is None or brightest["FLUX_BEST"] > best_star["FLUX_BEST"]:
                best_star = brightest

        if not frame_meds:
            self.log.debug(
                f"Position {int(position)}: no usable stars "
                f"(need >= {self['min_stars']}). Skipping point."
            )
            # still hand something to step_complete for display continuity
            star = self._fallback_star(last_frame_path)
            return None, None, 0, star, last_frame_path

        meds = np.array([m for m, _, _ in frame_meds])
        med = float(np.median(meds))
        # combine per-frame sigmas and add frame-to-frame scatter
        sig = float(np.median([s for _, s, _ in frame_meds]))
        if len(meds) > 1:
            sig = float(np.hypot(sig, np.std(meds)))

        best_star = dict(best_star)
        best_star["CHIMERA_FLAGS"] = green("OK")
        best_star["METRIC"] = med
        best_star["METRIC_SIGMA"] = sig
        best_star["METRIC_NAME"] = self._metric_name
        best_star["N_STARS"] = total_stars
        self.log.debug(
            f"Position {int(position)}: {self._metric_name}={med:.3f}+-{sig:.3f} "
            f"from {total_stars} stars over {len(frame_meds)} frame(s)."
        )
        return med, sig, total_stars, best_star, last_frame_path

    def _star_metric(self, star):
        """Star-image size in pixels: HFD (2*half-light radius) or FWHM."""
        if self._use_hfd:
            r = star.get("FLUX_RADIUS")
            if r is not None:
                return 2.0 * float(r)
        return float(star["FWHM_IMAGE"])

    def _select_stars(self, catalog, width, height, minmax):
        """Keep the brightest, well-behaved stars for the ensemble.

        Rejects flagged (saturated/blended/truncated), border, elongated and
        out-of-range sources, then returns the brightest ``n_stars``. This is
        where the fragile single-brightest-star choice (which is the most
        likely to be saturated at best focus) is replaced by a clean sample.
        """
        border = self["border_reject"]
        ell_max = self["ellipticity_max"]
        good = []
        for s in catalog:
            if s.get("FLAGS", 0) != 0:
                continue

            x, y = s["XWIN_IMAGE"], s["YWIN_IMAGE"]
            if width and height:
                if x < border or y < border or x > width - border or y > height - border:
                    continue

            ell = s.get("ELLIPTICITY")
            if ell is not None and ell > ell_max:
                continue

            # faint threshold-level noise clump, not a star
            snr = s.get("SNR_WIN")
            if snr is not None and snr < self["min_snr"]:
                continue

            m = self._star_metric(s)
            if not np.isfinite(m) or m <= 0:
                continue
            # narrower than any real PSF => hot pixel / cosmic ray
            if m < self["min_star_size"]:
                continue
            if minmax and (m <= minmax[0] or m >= minmax[1]):
                continue
            # legacy SExtractor Gaussian-FWHM failure sentinel
            if not self._use_hfd and abs(m - 4.18) <= 0.02:
                continue

            good.append(s)

        good.sort(key=lambda s: s["FLUX_BEST"], reverse=True)
        return good[: self["n_stars"]]

    def _fallback_star(self, frame_path):
        """A minimal star dict so step_complete/CLI never KeyError on a skip."""
        return {
            "XWIN_IMAGE": 0,
            "YWIN_IMAGE": 0,
            "FWHM_IMAGE": float("nan"),
            "FLUX_BEST": float("nan"),
            "METRIC": float("nan"),
            "METRIC_SIGMA": float("nan"),
            "METRIC_NAME": self._metric_name,
            "N_STARS": 0,
            "CHIMERA_FLAGS": red("No usable stars at this position."),
        }

    #
    # Imaging / extraction
    #

    def _take_image_and_resolve_stars(self):
        frame_path, frame = self._take_image()
        stars = self._find_stars(frame_path)

        return stars

    def _take_image(self):
        if self._debugging:
            try:
                frame = self._debug_images[self._debug_image]
                self._debug_image += 1

                img = Image.from_file(frame)
                srv = get_image_server(self)
                if srv is not None:
                    return srv.register(img)
                return frame, img
            except IndexError:
                raise ChimeraException("Cannot find debug images")

        self.image_request["filename"] = os.path.basename(
            ImageUtil.make_filename("focus-$DATE")
        )

        cam = self.get_cam()

        if self.filter:
            filter = self.get_filter()
            filter.set_filter(self.filter)

        frames = cam.expose(self.image_request)

        if not frames:
            raise Exception("Could not take an image")

        image = Image.from_url(frames[0])
        if image is None:
            raise ChimeraException(f"Could not load image from {frames[0]}")

        if not os.path.exists(image.filename):
            t0 = time.time()
            self.log.debug(f"Downloading image from server to {image.filename}")
            if not ImageUtil.download(image):
                raise ChimeraException(
                    f"Error downloading image {image.filename} from {image.http()}"
                )
            self.log.debug(
                "Finished download. Took %3.2f seconds" % (time.time() - t0)
            )

        return image.filename, image

    def _find_stars(self, frame_path):
        frame = Image.from_file(frame_path)

        config = {}
        config["PIXEL_SCALE"] = 0  # use WCS info
        config["BACK_TYPE"] = "AUTO"

        # CCD saturation level in ADUs.
        s = self.get_cam()["ccd_saturation_level"]
        if (
            s is not None
        ):  # If there is no ccd_saturation_level on the config, use the default.
            config["SATUR_LEVEL"] = s

        # improve speed with higher threshold
        config["DETECT_THRESH"] = 3.0

        # no output, please
        config["VERBOSE_TYPE"] = "QUIET"

        # our "star" dict entry will contain all these members
        config["PARAMETERS_LIST"] = self._sex_params()

        aux_fname = os.path.join(
            SYSTEM_CONFIG_DIRECTORY,
            self.current_run,
            os.path.splitext(os.path.basename(frame_path))[0],
        )
        catalog_name = aux_fname + ".catalog"
        config_name = aux_fname + ".config"
        try:
            return frame.extract(
                params=config, save_catalog=catalog_name, save_config=config_name
            )
        except WrongSExtractorfileError:
            # deployed core parser doesn't know FLUX_RADIUS/SNR_WIN: drop to the
            # legacy columns and the FWHM metric, then retry once
            if self._force_fwhm:
                raise
            self._force_fwhm = True
            self.log.warning(
                "Core catalog parser rejects FLUX_RADIUS/SNR_WIN; falling back "
                "to the FWHM metric on the legacy parameter list. Register those "
                "columns in chimera/util/sexcatalog.py to enable HFD."
            )
            config["PARAMETERS_LIST"] = self._sex_params()
            return frame.extract(
                params=config, save_catalog=catalog_name, save_config=config_name
            )

    def _sex_params(self):
        """SExtractor output columns; the HFD extras drop out on legacy cores.

        ELLIPTICITY is registered in every current core, so the shape cut
        survives the fallback; FLUX_RADIUS (HFD) and SNR_WIN are the ones a
        legacy parser rejects.
        """
        params = [
            "NUMBER",
            "XWIN_IMAGE",
            "YWIN_IMAGE",
            "FLUX_BEST",
            "FWHM_IMAGE",
            "ELLIPTICITY",
            "FLAGS",
        ]
        if not self._force_fwhm:
            params[5:5] = ["FLUX_RADIUS", "SNR_WIN"]
        return params

    def _find_best_star_to_focus(self, catalog):
        # simple plan: brighter star
        # FIXME: avoid "border" stars
        return self._find_brighter_star(catalog)

    def _find_brighter_star(self, catalog):
        fluxes = [star for star in catalog if star["FLAGS"] == 0]

        if not fluxes:  # empty catalog
            return False

        return max(fluxes, key=lambda star: star["FLUX_BEST"])


if __name__ == "__main__":
    x = Autofocus()
    # x.check_pointing()
    x._take_image()

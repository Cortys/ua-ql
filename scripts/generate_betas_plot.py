from __future__ import annotations

import argparse
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import gammaln, logsumexp
from scipy.stats import beta

BLUE = "#355FB3"
RED = "#B33535"
GREEN = "#3BB335"
BLACK = "#000000"
GRAY = "#A9A9A9"
HATCH_GRAY = "#3F3F3F"


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("beta distribution parameters must be positive")
    return parsed


def nonnegative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("counts must be non-negative")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot Pushdown-ACC beta densities or finite-sample beta-binomial masses as SVG files"
    )
    parser.add_argument("alpha_1", type=positive_float, help="Alpha parameter of the TPR beta distribution")
    parser.add_argument("beta_1", type=positive_float, help="Beta parameter of the TPR beta distribution")
    parser.add_argument("alpha_2", type=positive_float, help="Alpha parameter of the FPR beta distribution")
    parser.add_argument("beta_2", type=positive_float, help="Beta parameter of the FPR beta distribution")
    parser.add_argument(
        "test_pred_true",
        type=nonnegative_float,
        help="Number of predicted positive instances on the test set",
    )
    parser.add_argument(
        "test_pred_false",
        type=nonnegative_float,
        help="Number of predicted negative instances on the test set",
    )
    parser.add_argument("output", type=Path, help="Path to the beta-density SVG file")
    parser.add_argument(
        "--posterior-output",
        type=Path,
        help="Path to the posterior-density SVG file; defaults to <output stem>_posterior.svg",
    )
    parser.add_argument("--points", type=int, default=1000, help="Number of x-axis samples")
    parser.add_argument("--posterior-samples", type=int, default=10000000, help="Number of posterior samples")
    parser.add_argument("--posterior-bins", type=int, default=2048, help="Number of histogram bins")
    parser.add_argument("--posterior-seed", type=int, default=0, help="Random seed for posterior sampling")
    parser.add_argument(
        "--hpd-samples",
        type=int,
        default=10000000,
        help="Number of samples used to estimate HPD regions for the beta densities",
    )
    parser.add_argument(
        "--confidence-level",
        type=positive_float,
        default=0.95,
        help="Confidence level used for the HPD region overlays",
    )
    parser.add_argument(
        "--denominator-epsilon",
        type=positive_float,
        default=1e-6,
        help="Minimum denominator magnitude used by the Pushdown-ACC transformation",
    )
    parser.add_argument(
        "--fisher-epsilon",
        type=nonnegative_float,
        default=0.0,
        help="Optional Fisher-angle transfer radius applied to sampled TPR/FPR before the posterior transform",
    )
    parser.add_argument(
        "--transfer-beta-curves",
        action="store_true",
        help="Apply --fisher-epsilon to the beta-density SVG curves as well as to the posterior SVG",
    )
    parser.add_argument(
        "--finite-sample-pushdown-acc",
        action="store_true",
        help="Use exact finite-sample beta-binomial Pushdown-ACC masses instead of continuous beta densities",
    )
    parser.add_argument(
        "--support-strategy",
        choices=("clip", "reject_small_denominator", "regularize_denominator"),
        default="reject_small_denominator",
        help="Support handling used by the Pushdown-ACC posterior transform",
    )
    parser.add_argument(
        "--bar-samples",
        type=int,
        default=3,
        help="Number of additional knobbed bars to draw beneath the primary mode bar",
    )
    parser.add_argument(
        "--bar-seed",
        type=int,
        default=5,
        help="Random seed for sampled knobbed bars",
    )
    parser.add_argument(
        "--bar-min-distance",
        type=positive_float,
        default=0.05,
        help="Minimum distance enforced between sampled bar endpoints and from the respective beta modes",
    )
    parser.add_argument("--width", type=float, default=6.0, help="Figure width in inches")
    parser.add_argument("--height", type=float, default=4.0, help="Figure height in inches")
    return parser.parse_args()


def open_unit_interval(points: int) -> np.ndarray:
    return np.linspace(np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0), points)


class DensityCurve(NamedTuple):
    density: np.ndarray
    mean: float
    hpd_interval: tuple[float, float]
    color: str
    fill_color: str | None = None
    show_mean: bool = True
    show_hpd_fill: bool = True
    discrete: bool = False


class VerticalMarker(NamedTuple):
    x: float
    y: float | None
    color: str
    linestyle: str = "--"
    linewidth: float = 1.5


class HorizontalMarker(NamedTuple):
    x0: float
    x1: float
    y: float
    color: str
    linestyle: str = "-"
    linewidth: float = 1.5
    alpha: float = 1.0


class VerticalSegment(NamedTuple):
    x: float
    y0: float
    y1: float
    color: str
    linestyle: str = ":"
    linewidth: float = 1.2
    alpha: float = 1.0


class PointMarker(NamedTuple):
    x: float
    y: float
    color: str
    size: float = 70.0
    edgecolor: str = "#FFFFFF"
    linewidth: float = 0.8
    alpha: float = 1.0


def hpd_interval(samples: np.ndarray, confidence_level: float) -> tuple[float, float]:
    sorted_samples = np.sort(np.clip(np.asarray(samples, dtype=float), 0.0, 1.0))
    if sorted_samples.size == 0:
        return 0.0, 1.0

    m = max(1, int(np.ceil(confidence_level * len(sorted_samples))))
    if m >= len(sorted_samples):
        return 0.0, 1.0

    mids = np.concatenate((
        np.array([0.0]),
        0.5 * (sorted_samples[:-1] + sorted_samples[1:]),
        np.array([1.0]),
    ))
    widths = mids[m:] - mids[:-m]
    min_idx = int(np.argmin(widths))
    return float(mids[min_idx]), float(mids[min_idx + m])


def hpd_interval_from_mass(grid: np.ndarray, probability_mass: np.ndarray, confidence_level: float) -> tuple[float, float]:
    grid = np.asarray(grid, dtype=float)
    probability_mass = np.asarray(probability_mass, dtype=float)
    if grid.size == 0 or probability_mass.size == 0:
        return 0.0, 1.0

    probability_mass = np.clip(probability_mass, 0.0, None)
    total = float(np.sum(probability_mass))
    if total <= 0:
        return float(grid[0]), float(grid[-1])

    probability_mass = probability_mass / total
    cdf = np.concatenate((np.asarray([0.0]), np.cumsum(probability_mass)))
    best_low = 0
    best_high = len(grid) - 1
    best_width = float(grid[-1] - grid[0])
    for low in range(len(grid)):
        high = int(np.searchsorted(cdf, cdf[low] + confidence_level, side="left") - 1)
        if high >= len(grid):
            continue
        width = float(grid[high] - grid[low])
        if width < best_width:
            best_low = low
            best_high = high
            best_width = width
    return float(grid[best_low]), float(grid[best_high])


def log_beta_binomial_pmf(k: np.ndarray | int | float, n: int, alpha: float, beta_param: float) -> np.ndarray:
    k_arr = np.asarray(k, dtype=float)
    log_pmf = np.full_like(k_arr, -np.inf, dtype=float)
    valid = (0 <= k_arr) & (k_arr <= n) & np.isfinite(k_arr)
    if not np.any(valid):
        return log_pmf

    k_valid = k_arr[valid]
    log_choose = gammaln(n + 1.0) - gammaln(k_valid + 1.0) - gammaln(n - k_valid + 1.0)
    log_beta_num = gammaln(k_valid + alpha) + gammaln(n - k_valid + beta_param) - gammaln(n + alpha + beta_param)
    log_beta_den = gammaln(alpha) + gammaln(beta_param) - gammaln(alpha + beta_param)
    log_pmf[valid] = log_choose + log_beta_num - log_beta_den
    return log_pmf


def beta_binomial_mass_curve(
    n: int,
    *,
    alpha: float,
    beta_param: float,
    confidence_level: float,
    color: str,
) -> tuple[np.ndarray, DensityCurve]:
    if n <= 0:
        x = np.asarray([0.0])
        mass = np.asarray([1.0])
    else:
        counts = np.arange(n + 1)
        x = counts / n
        mass = np.exp(log_beta_binomial_pmf(counts, n=n, alpha=alpha, beta_param=beta_param))
        mass = mass / float(np.sum(mass))
    return x, DensityCurve(
        density=mass,
        mean=alpha / (alpha + beta_param),
        hpd_interval=hpd_interval_from_mass(x, mass, confidence_level),
        color=color,
        fill_color=None,
        show_mean=False,
        show_hpd_fill=False,
        discrete=True,
    )


def log_beta_binomial_convolution_pmf(
    *,
    predicted_positive_count: int,
    true_positive_count: int,
    sample_size: int,
    tpr_alpha: float,
    tpr_beta: float,
    fpr_alpha: float,
    fpr_beta: float,
) -> float:
    if not 0 <= true_positive_count <= sample_size:
        return float("-inf")
    if not 0 <= predicted_positive_count <= sample_size:
        return float("-inf")

    false_count = sample_size - true_positive_count
    u_min = max(0, predicted_positive_count - false_count)
    u_max = min(true_positive_count, predicted_positive_count)
    if u_min > u_max:
        return float("-inf")

    u = np.arange(u_min, u_max + 1)
    log_terms = log_beta_binomial_pmf(u, true_positive_count, tpr_alpha, tpr_beta) + log_beta_binomial_pmf(
        predicted_positive_count - u,
        false_count,
        fpr_alpha,
        fpr_beta,
    )
    return float(logsumexp(log_terms))


def finite_sample_posterior(
    *,
    predicted_positive_count: int,
    sample_size: int,
    tpr_alpha: float,
    tpr_beta: float,
    fpr_alpha: float,
    fpr_beta: float,
) -> tuple[np.ndarray, np.ndarray]:
    grid = np.arange(sample_size + 1, dtype=float) / sample_size
    log_mass = np.asarray(
        [
            log_beta_binomial_convolution_pmf(
                predicted_positive_count=predicted_positive_count,
                true_positive_count=true_positive_count,
                sample_size=sample_size,
                tpr_alpha=tpr_alpha,
                tpr_beta=tpr_beta,
                fpr_alpha=fpr_alpha,
                fpr_beta=fpr_beta,
            )
            for true_positive_count in range(sample_size + 1)
        ],
        dtype=float,
    )
    log_norm = logsumexp(log_mass)
    if not np.isfinite(log_norm):
        raise ValueError("finite-sample posterior has no finite mass")
    return grid, np.exp(log_mass - log_norm)


def top_convolution_pairs(
    *,
    predicted_positive_count: int,
    true_positive_count: int,
    sample_size: int,
    tpr_alpha: float,
    tpr_beta: float,
    fpr_alpha: float,
    fpr_beta: float,
    num_pairs: int,
) -> list[tuple[float, float]]:
    false_count = sample_size - true_positive_count
    u_min = max(0, predicted_positive_count - false_count)
    u_max = min(true_positive_count, predicted_positive_count)
    if num_pairs <= 0 or u_min > u_max:
        return []

    u = np.arange(u_min, u_max + 1)
    v = predicted_positive_count - u
    log_terms = log_beta_binomial_pmf(u, true_positive_count, tpr_alpha, tpr_beta) + log_beta_binomial_pmf(
        v,
        false_count,
        fpr_alpha,
        fpr_beta,
    )
    order = np.argsort(-log_terms, kind="stable")[:num_pairs]
    blue_denominator = max(true_positive_count, 1)
    red_denominator = max(false_count, 1)
    return [(float(u[idx] / blue_denominator), float(v[idx] / red_denominator)) for idx in order]


def plot_density_lines(
    x: np.ndarray,
    curves: list[DensityCurve],
    output: Path,
    *,
    width: float,
    height: float,
    extra_markers: list[VerticalMarker] | None = None,
    horizontal_markers: list[HorizontalMarker] | None = None,
    vertical_segments: list[VerticalSegment] | None = None,
    point_markers: list[PointMarker] | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(width, height))
    for curve in curves:
        hpd_low, hpd_high = curve.hpd_interval
        curve_x = np.asarray(x, dtype=float)
        if len(curve_x) != len(curve.density):
            curve_x = np.linspace(0.0, 1.0, len(curve.density))
        color = curve.color
        if curve.show_hpd_fill:
            hpd_mask = (curve_x >= hpd_low) & (curve_x <= hpd_high)
            if np.any(hpd_mask):
                if curve.discrete:
                    diffs = np.diff(np.unique(curve_x))
                    bar_width = 0.8 * float(np.min(diffs)) if diffs.size > 0 else 0.02
                    ax.bar(
                        curve_x[hpd_mask],
                        curve.density[hpd_mask],
                        width=bar_width,
                        align="center",
                        color=curve.fill_color or color,
                        alpha=0.24,
                        hatch="//////",
                        edgecolor=HATCH_GRAY,
                        linewidth=0.8,
                        zorder=1,
                    )
                else:
                    ax.fill_between(
                        curve_x[hpd_mask],
                        0.0,
                        curve.density[hpd_mask],
                        color=curve.fill_color or color,
                        alpha=0.24,
                        hatch="//////",
                        edgecolor=HATCH_GRAY,
                        linewidth=0.8,
                        zorder=1,
                    )
        if curve.discrete:
            ax.vlines(curve_x, 0.0, curve.density, colors=curve.color, linewidth=1.4, zorder=2)
            ax.scatter(curve_x, curve.density, s=18.0, color=curve.color, edgecolors=curve.color, linewidths=0.4, zorder=3)
        else:
            ax.plot(curve_x, curve.density, linewidth=2.0, color=curve.color, zorder=2)
        if curve.show_mean:
            mean_x = float(np.clip(curve.mean, 0.0, 1.0))
            mean_y = float(np.interp(mean_x, curve_x, curve.density))
            ax.vlines(mean_x, 0.0, mean_y, colors=color, linewidth=1.5, linestyles="--", zorder=3)

    y_top = float(ax.get_ylim()[1])
    for marker in extra_markers or []:
        marker_x = float(np.clip(marker.x, 0.0, 1.0))
        marker_y = y_top if marker.y is None else max(0.0, float(marker.y))
        ax.vlines(
            marker_x,
            0.0,
            marker_y,
            colors=marker.color,
            linewidth=marker.linewidth,
            linestyles=marker.linestyle,
            zorder=3,
        )
    for marker in horizontal_markers or []:
        ax.hlines(
            max(0.0, float(marker.y)),
            float(np.clip(marker.x0, 0.0, 1.0)),
            float(np.clip(marker.x1, 0.0, 1.0)),
            colors=marker.color,
            linewidth=marker.linewidth,
            linestyles=marker.linestyle,
            alpha=marker.alpha,
            zorder=3,
        )
    for marker in vertical_segments or []:
        ax.vlines(
            float(np.clip(marker.x, 0.0, 1.0)),
            max(0.0, float(marker.y0)),
            max(0.0, float(marker.y1)),
            colors=marker.color,
            linewidth=marker.linewidth,
            linestyles=marker.linestyle,
            alpha=marker.alpha,
            zorder=3,
        )
    for marker in point_markers or []:
        ax.scatter(
            [float(np.clip(marker.x, 0.0, 1.0))],
            [max(0.0, float(marker.y))],
            s=marker.size,
            color=marker.color,
            edgecolors=marker.edgecolor,
            linewidths=marker.linewidth,
            alpha=marker.alpha,
            zorder=4,
        )
    ax.set_xlim(0.0, 1.0)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="svg", bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def derive_posterior_output(beta_output: Path) -> Path:
    return beta_output.with_name(f"{beta_output.stem}_posterior.svg")


def transform_q(
    q_hat_c: float,
    p_plus: np.ndarray,
    p_minus: np.ndarray,
    *,
    denominator_epsilon: float,
    support_strategy: str,
) -> tuple[np.ndarray, np.ndarray]:
    p_plus = np.asarray(p_plus, dtype=float)
    p_minus = np.asarray(p_minus, dtype=float)
    den = p_plus - p_minus

    finite = np.isfinite(p_plus) & np.isfinite(p_minus)
    valid_den = np.abs(den) >= denominator_epsilon

    if support_strategy == "regularize_denominator":
        num = q_hat_c - p_minus
        den = np.where(valid_den, den, np.sign(den) * denominator_epsilon)
        den = np.where(np.abs(den) > 0, den, np.where(num < 0.0, -denominator_epsilon, denominator_epsilon))
        q = num / den
        return np.clip(q, 0.0, 1.0), finite

    safe_den = np.where(valid_den, den, np.nan)
    q = (q_hat_c - p_minus) / safe_den

    if support_strategy == "clip":
        q = np.clip(np.nan_to_num(q, nan=0.5, posinf=1.0, neginf=0.0), 0.0, 1.0)
        return q, finite

    if support_strategy == "reject_small_denominator":
        in_support = (q >= 0.0) & (q <= 1.0)
        return q, finite & valid_den & in_support

    raise RuntimeError(f"unexpected support strategy {support_strategy}")


def sample_transfer_delta(epsilon: float, size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    u = rng.uniform(0.0, 1.0, size=size)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=size)
    rho = epsilon * np.sqrt(u)
    return rho * np.cos(phi), rho * np.sin(phi)


def apply_fisher_transfer(
    p_plus: np.ndarray,
    p_minus: np.ndarray,
    *,
    epsilon: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if epsilon == 0.0:
        return p_plus, p_minus

    theta_plus = 2.0 * np.arcsin(np.sqrt(p_plus))
    theta_minus = 2.0 * np.arcsin(np.sqrt(p_minus))
    target_plus = np.empty_like(p_plus, dtype=float)
    target_minus = np.empty_like(p_minus, dtype=float)
    pending = np.ones_like(p_plus, dtype=bool)

    while np.any(pending):
        idx = np.flatnonzero(pending)
        delta_plus, delta_minus = sample_transfer_delta(epsilon, len(idx), rng)
        cand_plus = theta_plus[idx] + delta_plus
        cand_minus = theta_minus[idx] + delta_minus
        accepted = (0.0 <= cand_plus) & (cand_plus <= np.pi) & (0.0 <= cand_minus) & (cand_minus <= np.pi)
        if np.any(accepted):
            accepted_idx = idx[accepted]
            target_plus[accepted_idx] = np.sin(cand_plus[accepted] / 2.0) ** 2
            target_minus[accepted_idx] = np.sin(cand_minus[accepted] / 2.0) ** 2
            pending[accepted_idx] = False

    return target_plus, target_minus


def sample_pushdown_acc_posterior(
    *,
    q_hat_c: float,
    tpr_alpha: float,
    tpr_beta: float,
    fpr_alpha: float,
    fpr_beta: float,
    posterior_samples: int,
    posterior_seed: int,
    fisher_epsilon: float,
    denominator_epsilon: float,
    support_strategy: str,
) -> np.ndarray:
    rng = np.random.default_rng(posterior_seed)
    p_plus = rng.beta(tpr_alpha, tpr_beta, size=posterior_samples)
    p_minus = rng.beta(fpr_alpha, fpr_beta, size=posterior_samples)
    if fisher_epsilon > 0.0:
        p_plus, p_minus = apply_fisher_transfer(
            p_plus,
            p_minus,
            epsilon=fisher_epsilon,
            rng=np.random.default_rng((posterior_seed + 1_000_003) % (2**32)),
        )
    q_samples, valid = transform_q(
        q_hat_c,
        p_plus,
        p_minus,
        denominator_epsilon=denominator_epsilon,
        support_strategy=support_strategy,
    )
    valid_q = q_samples[valid]
    if valid_q.size == 0:
        tpr_mean = tpr_alpha / (tpr_alpha + tpr_beta)
        fpr_mean = fpr_alpha / (fpr_alpha + fpr_beta)
        q_fallback, _ = transform_q(
            q_hat_c,
            np.asarray([tpr_mean]),
            np.asarray([fpr_mean]),
            denominator_epsilon=denominator_epsilon,
            support_strategy=support_strategy,
        )
        return np.asarray([float(np.clip(q_fallback[0], 0.0, 1.0))], dtype=float)
    return valid_q


def plug_in_estimate(
    *,
    q_hat_c: float,
    p_plus: float,
    p_minus: float,
    denominator_epsilon: float,
    support_strategy: str,
) -> float:
    q_arr, _ = transform_q(
        q_hat_c,
        np.asarray([p_plus], dtype=float),
        np.asarray([p_minus], dtype=float),
        denominator_epsilon=denominator_epsilon,
        support_strategy=support_strategy,
    )
    q = float(q_arr[0])
    if not np.isfinite(q):
        q = q_hat_c
    return float(np.clip(q, 0.0, 1.0))


def histogram_density(samples: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray]:
    hist, edges = np.histogram(samples, bins=bins, range=(0.0, 1.0), density=True)
    centers = (edges[:-1] + edges[1:]) / 2.0
    bin_width = edges[1] - edges[0]

    if samples.size > 1:
        std = float(np.std(samples, ddof=1))
        q75, q25 = np.percentile(samples, [75, 25])
        iqr = float(q75 - q25)
        robust_scale = min(std, iqr / 1.34) if iqr > 0 else std
        bandwidth = 0.9 * robust_scale * samples.size ** (-1.0 / 5.0)
    else:
        bandwidth = 0.0

    if not np.isfinite(bandwidth) or bandwidth <= 0:
        bandwidth = 2.0 * bin_width

    sigma_bins = max(bandwidth / bin_width, 1.0)
    smoothed = gaussian_filter1d(hist, sigma=sigma_bins, mode="nearest")
    area = float(np.sum(smoothed) * bin_width)
    if area > 0:
        smoothed = smoothed / area

    return centers, smoothed


def density_mode(x: np.ndarray, density: np.ndarray) -> float:
    if density.size == 0:
        return 0.0
    return float(x[int(np.argmax(density))])


def beta_curve(
    x: np.ndarray,
    *,
    alpha: float,
    beta_param: float,
    hpd_samples: int,
    confidence_level: float,
    rng: np.random.Generator,
    color: str,
) -> DensityCurve:
    samples = rng.beta(alpha, beta_param, size=hpd_samples)
    return DensityCurve(
        density=beta.pdf(x, alpha, beta_param),
        mean=alpha / (alpha + beta_param),
        hpd_interval=hpd_interval(samples, confidence_level),
        color=color,
        fill_color=None,
        show_mean=False,
        show_hpd_fill=False,
    )


def sampled_curve(
    samples: np.ndarray,
    *,
    bins: int,
    confidence_level: float,
    color: str,
) -> tuple[np.ndarray, DensityCurve]:
    centers, density = histogram_density(samples, bins)
    return centers, DensityCurve(
        density=density,
        mean=float(np.mean(samples)),
        hpd_interval=hpd_interval(samples, confidence_level),
        color=color,
        fill_color=None,
        show_mean=False,
        show_hpd_fill=False,
    )


def beta_mode(alpha: float, beta_param: float) -> float:
    if alpha > 1.0 and beta_param > 1.0:
        return (alpha - 1.0) / (alpha + beta_param - 2.0)
    if alpha <= 1.0 and beta_param > 1.0:
        return 0.0
    if alpha > 1.0 and beta_param <= 1.0:
        return 1.0
    return 0.0


def sample_valid_bar_pairs(
    *,
    alpha_1: float,
    beta_1: float,
    alpha_2: float,
    beta_2: float,
    target: float,
    mode_1: float,
    mode_2: float,
    num_pairs: int,
    seed: int,
    min_distance: float,
    fisher_epsilon: float = 0.0,
) -> list[tuple[float, float]]:
    if num_pairs <= 0:
        return []

    rng = np.random.default_rng(seed)
    pairs: list[tuple[float, float]] = []
    batch_size = max(32, num_pairs * 8)
    max_rounds = 100

    for _ in range(max_rounds):
        blue_samples = rng.beta(alpha_1, beta_1, size=batch_size)
        red_samples = rng.beta(alpha_2, beta_2, size=batch_size)
        if fisher_epsilon > 0.0:
            blue_samples, red_samples = apply_fisher_transfer(
                blue_samples,
                red_samples,
                epsilon=fisher_epsilon,
                rng=rng,
            )
        valid_mask = ((blue_samples < target) & (red_samples > target)) | (
            (blue_samples > target) & (red_samples < target)
        )
        for blue, red in zip(blue_samples[valid_mask], red_samples[valid_mask], strict=False):
            blue = float(blue)
            red = float(red)
            if abs(blue - mode_1) < min_distance or abs(red - mode_2) < min_distance:
                continue
            if any(
                abs(blue - existing_blue) < min_distance or abs(red - existing_red) < min_distance
                for existing_blue, existing_red in pairs
            ):
                continue
            pairs.append((blue, red))
            if len(pairs) >= num_pairs:
                return pairs[:num_pairs]

    return pairs[:num_pairs]


def main() -> None:
    args = parse_args()
    if args.points < 2:
        raise ValueError("--points must be at least 2")
    if args.posterior_samples <= 0:
        raise ValueError("--posterior-samples must be positive")
    if args.posterior_bins < 2:
        raise ValueError("--posterior-bins must be at least 2")
    if args.hpd_samples <= 0:
        raise ValueError("--hpd-samples must be positive")
    if args.bar_samples < 0:
        raise ValueError("--bar-samples must be non-negative")
    if not 0 < args.confidence_level < 1:
        raise ValueError("--confidence-level must be in (0, 1)")
    if args.finite_sample_pushdown_acc and args.fisher_epsilon > 0.0:
        raise ValueError("--finite-sample-pushdown-acc does not support --fisher-epsilon > 0")
    if args.finite_sample_pushdown_acc and args.transfer_beta_curves:
        raise ValueError("--finite-sample-pushdown-acc does not support --transfer-beta-curves")

    total_test_predictions = args.test_pred_true + args.test_pred_false
    if total_test_predictions <= 0:
        raise ValueError("test predicted counts must sum to a positive value")
    if args.finite_sample_pushdown_acc:
        if not np.isclose(args.test_pred_true, round(args.test_pred_true)) or not np.isclose(
            args.test_pred_false,
            round(args.test_pred_false),
        ):
            raise ValueError("--finite-sample-pushdown-acc requires integer test predicted counts")
        predicted_positive_count = int(round(args.test_pred_true))
        sample_size = int(round(total_test_predictions))
    else:
        predicted_positive_count = 0
        sample_size = 0

    posterior_output = args.posterior_output or derive_posterior_output(args.output)

    x = open_unit_interval(args.points)
    q_hat_c = args.test_pred_true / total_test_predictions
    beta_rng = np.random.default_rng(args.posterior_seed)

    if args.finite_sample_pushdown_acc:
        posterior_x, posterior_mass = finite_sample_posterior(
            predicted_positive_count=predicted_positive_count,
            sample_size=sample_size,
            tpr_alpha=args.alpha_1,
            tpr_beta=args.beta_1,
            fpr_alpha=args.alpha_2,
            fpr_beta=args.beta_2,
        )
        finite_mode_count = int(np.argmax(posterior_mass))
        beta_x_1, beta_curve_1 = beta_binomial_mass_curve(
            finite_mode_count,
            alpha=args.alpha_1,
            beta_param=args.beta_1,
            confidence_level=args.confidence_level,
            color=BLUE,
        )
        beta_x_2, beta_curve_2 = beta_binomial_mass_curve(
            sample_size - finite_mode_count,
            alpha=args.alpha_2,
            beta_param=args.beta_2,
            confidence_level=args.confidence_level,
            color=RED,
        )
        blue_mode_x = density_mode(beta_x_1, beta_curve_1.density)
        red_mode_x = density_mode(beta_x_2, beta_curve_2.density)
    elif args.transfer_beta_curves and args.fisher_epsilon > 0.0:
        beta_samples_1 = beta_rng.beta(args.alpha_1, args.beta_1, size=args.hpd_samples)
        beta_samples_2 = beta_rng.beta(args.alpha_2, args.beta_2, size=args.hpd_samples)
        beta_samples_1, beta_samples_2 = apply_fisher_transfer(
            beta_samples_1,
            beta_samples_2,
            epsilon=args.fisher_epsilon,
            rng=np.random.default_rng((args.posterior_seed + 2_000_003) % (2**32)),
        )
        beta_x_1, beta_curve_1 = sampled_curve(
            beta_samples_1,
            bins=args.points,
            confidence_level=args.confidence_level,
            color=BLUE,
        )
        beta_x_2, beta_curve_2 = sampled_curve(
            beta_samples_2,
            bins=args.points,
            confidence_level=args.confidence_level,
            color=RED,
        )
        blue_mode_x = density_mode(beta_x_1, beta_curve_1.density)
        red_mode_x = density_mode(beta_x_2, beta_curve_2.density)
    else:
        beta_x_1 = x
        beta_x_2 = x
        beta_curve_1 = beta_curve(
            x,
            alpha=args.alpha_1,
            beta_param=args.beta_1,
            hpd_samples=args.hpd_samples,
            confidence_level=args.confidence_level,
            rng=beta_rng,
            color=BLUE,
        )
        beta_curve_2 = beta_curve(
            x,
            alpha=args.alpha_2,
            beta_param=args.beta_2,
            hpd_samples=args.hpd_samples,
            confidence_level=args.confidence_level,
            rng=beta_rng,
            color=RED,
        )
        blue_mode_x = beta_mode(args.alpha_1, args.beta_1)
        red_mode_x = beta_mode(args.alpha_2, args.beta_2)

    beta_markers = [
        VerticalMarker(
            x=blue_mode_x,
            y=None,
            color=BLUE,
            linestyle="-",
        ),
        VerticalMarker(
            x=red_mode_x,
            y=None,
            color=RED,
            linestyle="-",
        ),
        VerticalMarker(
            x=q_hat_c,
            y=None,
            color=BLACK,
            linestyle="-.",
        ),
    ]
    guide_y = float(np.interp(red_mode_x, beta_x_2, beta_curve_2.density))
    beta_weight_guides = [
        HorizontalMarker(
            x0=blue_mode_x,
            x1=q_hat_c,
            y=guide_y,
            color=BLUE,
            linewidth=4.0,
        ),
        HorizontalMarker(
            x0=red_mode_x,
            x1=q_hat_c,
            y=guide_y,
            color=RED,
            linewidth=4.0,
        ),
    ]
    beta_knob = [
        PointMarker(
            x=q_hat_c,
            y=guide_y,
            color=BLACK,
            size=85.0,
        )
    ]
    sampled_guides: list[HorizontalMarker] = []
    sampled_connectors: list[VerticalSegment] = []
    sampled_knobs: list[PointMarker] = []
    if args.bar_samples > 0:
        if args.finite_sample_pushdown_acc:
            sampled_pairs = top_convolution_pairs(
                predicted_positive_count=predicted_positive_count,
                true_positive_count=finite_mode_count,
                sample_size=sample_size,
                tpr_alpha=args.alpha_1,
                tpr_beta=args.beta_1,
                fpr_alpha=args.alpha_2,
                fpr_beta=args.beta_2,
                num_pairs=args.bar_samples,
            )
        else:
            sampled_pairs = sample_valid_bar_pairs(
                alpha_1=args.alpha_1,
                beta_1=args.beta_1,
                alpha_2=args.alpha_2,
                beta_2=args.beta_2,
                target=q_hat_c,
                mode_1=blue_mode_x,
                mode_2=red_mode_x,
                num_pairs=args.bar_samples,
                seed=args.bar_seed,
                min_distance=args.bar_min_distance,
                fisher_epsilon=args.fisher_epsilon if args.transfer_beta_curves else 0.0,
            )
        step = guide_y / (max(len(sampled_pairs), 1) + 3.5)
        for idx, (blue_sample, red_sample) in enumerate(sampled_pairs, start=1):
            sample_y = max(0.0, guide_y - idx * step)
            sampled_guides.extend([
                HorizontalMarker(
                    x0=float(blue_sample),
                    x1=q_hat_c,
                    y=sample_y,
                    color=BLUE,
                    linewidth=4.0,
                    alpha=0.4,
                ),
                HorizontalMarker(
                    x0=float(red_sample),
                    x1=q_hat_c,
                    y=sample_y,
                    color=RED,
                    linewidth=4.0,
                    alpha=0.4,
                ),
            ])
            sampled_connectors.extend([
                VerticalSegment(
                    x=blue_sample,
                    y0=sample_y,
                    y1=float(np.interp(blue_sample, beta_x_1, beta_curve_1.density)),
                    color=BLUE,
                    alpha=0.55,
                ),
                VerticalSegment(
                    x=red_sample,
                    y0=sample_y,
                    y1=float(np.interp(red_sample, beta_x_2, beta_curve_2.density)),
                    color=RED,
                    alpha=0.55,
                ),
            ])
            sampled_knobs.append(
                PointMarker(
                    x=q_hat_c,
                    y=sample_y,
                    color=BLACK,
                    size=72.0,
                    alpha=0.6,
                )
            )
    plot_density_lines(
        beta_x_1,
        [beta_curve_1, beta_curve_2],
        args.output,
        width=args.width,
        height=args.height,
        extra_markers=beta_markers,
        horizontal_markers=beta_weight_guides + sampled_guides,
        vertical_segments=sampled_connectors,
        point_markers=beta_knob + sampled_knobs,
    )

    if args.finite_sample_pushdown_acc:
        acc_p_plus = beta_mode(args.alpha_1, args.beta_1)
        acc_p_minus = beta_mode(args.alpha_2, args.beta_2)
    else:
        acc_p_plus = blue_mode_x
        acc_p_minus = red_mode_x

    acc_mode_estimate = plug_in_estimate(
        q_hat_c=q_hat_c,
        p_plus=acc_p_plus,
        p_minus=acc_p_minus,
        denominator_epsilon=args.denominator_epsilon,
        support_strategy=args.support_strategy,
    )
    if args.finite_sample_pushdown_acc:
        posterior_density = posterior_mass
        posterior_curve = DensityCurve(
            density=posterior_density,
            mean=float(np.sum(posterior_x * posterior_mass)),
            hpd_interval=hpd_interval_from_mass(posterior_x, posterior_mass, args.confidence_level),
            color=BLACK,
            fill_color=GRAY,
            discrete=True,
        )
    else:
        q_samples = sample_pushdown_acc_posterior(
            q_hat_c=q_hat_c,
            tpr_alpha=args.alpha_1,
            tpr_beta=args.beta_1,
            fpr_alpha=args.alpha_2,
            fpr_beta=args.beta_2,
            posterior_samples=args.posterior_samples,
            posterior_seed=args.posterior_seed,
            fisher_epsilon=args.fisher_epsilon,
            denominator_epsilon=args.denominator_epsilon,
            support_strategy=args.support_strategy,
        )
        posterior_x, posterior_density = histogram_density(q_samples, args.posterior_bins)
        posterior_curve = DensityCurve(
            density=posterior_density,
            mean=float(np.mean(q_samples)),
            hpd_interval=hpd_interval(q_samples, args.confidence_level),
            color=BLACK,
            fill_color=GRAY,
        )
    plot_density_lines(
        posterior_x,
        [posterior_curve],
        posterior_output,
        width=args.width,
        height=args.height,
        extra_markers=[
            VerticalMarker(
                x=acc_mode_estimate,
                y=float(np.interp(acc_mode_estimate, posterior_x, posterior_density)),
                color=BLACK,
                linestyle="-",
            ),
        ],
    )


if __name__ == "__main__":
    main()

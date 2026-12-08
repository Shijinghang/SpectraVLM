"""Verify frozen predictions and build the Results 3.1 scientific figures."""

import hashlib
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[2]
PAPER = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/multisurvey_v2_all_epoch3"
METRICS = PAPER / "support/original_unconditioned_metrics.json"
OUTPUT = ROOT / "results/paper_reproduction"
CLASSES = ["STAR", "GALAXY", "QSO"]
PRIMARY = ["desi_joint", "lamost_paired_joint", "sdss_spectrum"]
VIEWS = ["desi_joint", "desi_spectrum", "desi_catalog_only", "lamost_paired_joint",
         "lamost_paired_spectrum", "lamost_paired_catalog_only", "sdss_spectrum"]
COLORS = {"joint": "#126675", "spectrum": "#557ca7", "catalog_only": "#b46b37"}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def regression(reference, prediction):
    error = prediction - reference
    d = error / (1 + reference)
    return dict(n=len(d), mae=float(np.mean(np.abs(error))),
                nmad=float(1.4826 * np.median(np.abs(d - np.median(d)))),
                outliers=int(np.count_nonzero(np.abs(d) > .15)),
                eta15=float(np.mean(np.abs(d) > .15)))


def load(view, expected, source_hashes):
    folder = RUN / "evaluation" / view
    verification = read(folder / "verification.json")
    assert verification["passed"] and (folder / "COMPLETED").exists()
    protocol = read(folder / "protocol.json")
    paths = [folder / "predictions.jsonl", folder / "protocol.json", folder / "metrics.json"]
    assert sha(paths[0]) == verification["predictions_sha256"]
    assert sha(paths[2]) == verification["metrics_sha256"]
    data = ROOT / protocol["config"]["data"]
    for name, digest in protocol["file_sha256"].items():
        assert sha(data / name) == digest
        paths.append(data / name)
    parser_path = folder / "implementation/code/spectral_llm/spectral_llm/evaluation/answers.py"
    assert sha(parser_path) == verification["parser_sha256"]
    paths.append(parser_path)
    spec = importlib.util.spec_from_file_location("frozen_parser_" + view, parser_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    labels = {str(r["target_id"]): r for r in read(data / "test_labels.json")}
    raw_rows = [json.loads(s) for s in (folder / "predictions.jsonl").read_text().splitlines()]
    raw = {str(r["target_id"]): r for r in raw_rows}
    assert len(raw) == len(raw_rows) == len(labels)
    assert set(raw) == set(labels)
    answers = {t: module.parse(row["generated"], output_schema="direct") for t, row in raw.items()}
    ids = sorted(labels)
    truth = [labels[t]["class"] for t in ids]
    predictions = [answers[t]["class"] or "INVALID" for t in ids]
    assert np.isclose(accuracy_score(truth, predictions), expected["classification"]["accuracy"])
    assert np.isclose(f1_score(truth, predictions, labels=CLASSES, average="macro"), expected["classification"]["macro_f1"])
    cm = confusion_matrix(truth, predictions, labels=CLASSES + ["INVALID"])
    for i, c in enumerate(CLASSES):
        assert list(cm[i]) == [expected["classification"]["confusion"][c][p] for p in CLASSES + ["INVALID"]]
    arrays = {}
    for c in ("GALAXY", "QSO"):
        eligible = [t for t in ids if labels[t]["class"] == c]
        valid = [t for t in eligible if answers[t]["redshift"] is not None]
        ref = np.array([labels[t]["redshift"] for t in valid])
        pred = np.array([answers[t]["redshift"] for t in valid])
        stats = regression(ref, pred)
        e = expected["redshift_by_class"][c]
        assert stats["n"] == e["valid"] and len(eligible) == e["eligible"]
        for k in ("mae", "nmad"):
            assert np.isclose(stats[k], e[k], rtol=1e-11)
        assert stats["outliers"] == e["outlier_count_gt_0.15"]
        arrays[c] = dict(reference=ref, predicted=pred, residual=(pred - ref) / (1 + ref),
                         eligible=len(eligible), ids=valid)
    assert sum(a["json_valid"] for a in answers.values()) == expected["output"]["json_valid"]
    assert sum(r["token_limit_reached"] for r in raw.values()) == expected["output"]["truncated"]
    for path in paths:
        source_hashes[str(path.relative_to(ROOT))] = sha(path)
    return dict(labels=labels, answers=answers, cm=cm[:3, :3], arrays=arrays)


def save(fig, name):
    fig.savefig(OUTPUT / (name + ".pdf"), bbox_inches="tight", pad_inches=.04)
    fig.savefig(OUTPUT / (name + ".png"), dpi=300, bbox_inches="tight", pad_inches=.04)
    plt.close(fig)




def draw_confusion(ax, cm, title, cell_font=10):
    order = [CLASSES.index(c) for c in ("QSO", "STAR", "GALAXY")]
    cm = cm[np.ix_(order, order)]
    percentage = cm / cm.sum(axis=1, keepdims=True) * 100
    im = ax.imshow(percentage, cmap="Blues", vmin=0, vmax=100)
    for r in range(3):
        for c in range(3):
            ax.text(c, r, "%s\n(%.2f%%)" % (format(cm[r, c], ","), percentage[r, c]),
                    ha="center", va="center", fontsize=cell_font,
                    color="white" if percentage[r, c] > 60 else "black", linespacing=1.25)
    names = ["QSO", "Star", "Galaxy"]
    ax.set_xticks(range(3), names)
    ax.set_yticks(range(3), names)
    ax.set_xlabel("Prediction")
    ax.set_title(title, pad=7)
    ax.minorticks_off()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1)
    return im


def scatter_bounds(arrays):
    high = max(max(a["reference"].max(), a["predicted"].max()) for a in arrays)
    return (-.025 * high, 1.045 * high)


def draw_scatter(ax, a, bounds, title, cls, *, gridsize=90, stats_font=10.5, compact=False):
    outlier = np.abs(a["residual"]) > .15
    assert np.all((a["reference"] >= bounds[0]) & (a["reference"] <= bounds[1]))
    assert np.all((a["predicted"] >= bounds[0]) & (a["predicted"] <= bounds[1]))
    guide = np.linspace(*bounds, 300)
    lower, upper = guide - .15 * (1 + guide), guide + .15 * (1 + guide)
    ax.fill_between(guide, lower, upper, color="0.945", zorder=0)
    ax.plot(guide, guide, color="0.45", lw=.65, zorder=1)
    for boundary in (lower, upper):
        ax.plot(guide, boundary, color="red", lw=.85, ls="--", zorder=1)
    density = ax.hexbin(a["reference"][~outlier], a["predicted"][~outlier],
        gridsize=gridsize, extent=(*bounds, *bounds), mincnt=1, cmap="inferno",
        norm=LogNorm(vmin=1), linewidths=0, rasterized=True, zorder=2)
    assert int(density.get_array().sum()) == int((~outlier).sum())
    ax.scatter(a["reference"][outlier], a["predicted"][outlier], s=12,
        facecolors="red", edgecolors="black", marker="o", linewidths=.55, zorder=3)
    stats = regression(a["reference"], a["predicted"])
    lines = [r"$\sigma_{\rm NMAD}=%.3f\times10^{-3}$" % (1000 * stats["nmad"])]
    if not compact:
        lines.append(r"$\mathrm{MAE}=%.5f$" % stats["mae"])
    lines.append(r"$\eta_{0.15}=%.2f\%%$" % (100 * stats["eta15"]))
    label = "\n".join(lines)
    right = cls == "GALAXY"
    text = ax.text(.96 if right else .045, .07 if right else .96, label, transform=ax.transAxes,
                  ha="right" if right else "left", va="bottom" if right else "top", fontsize=stats_font,
                  linespacing=1.2, zorder=5)
    ax.set_xlim(bounds)
    ax.set_ylim(bounds)
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=bounds[1]-bounds[0]>=2))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=bounds[1]-bounds[0]>=2))
    ax.minorticks_on()
    ax.set_title(title + "\nN = %s" % format(len(a["reference"]), ","), pad=7)
    return density, text, stats


def density_scale(fig, collections, axes, *, compact=False):
    maximum = max(2., max(float(c.get_array().max()) for c in collections))
    norm = LogNorm(vmin=1, vmax=maximum)
    for c in collections:
        c.set_norm(norm)
    cb = fig.colorbar(collections[0], ax=axes, fraction=.018, pad=.018, aspect=20 if compact else 50,
                      label="Number per bin" if not compact else "N per bin")
    cb.ax.tick_params(which="both", direction="in", labelsize=9 if compact else 10.5)
    cb.outline.set_linewidth(.8)
    if compact:
        cb.ax.yaxis.label.set_size(9)
    return maximum


def verify_annotations(fig, annotations):
    # Place insets in an empty corner, without hiding any selected observation.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text, ax, a in annotations:
        locations = ax.transData.transform(np.c_[a["reference"], a["predicted"]])
        corners = [(text.get_position(), text.get_ha(), text.get_va()),
                   ((.045,.96),"left","top"), ((.96,.07),"right","bottom"),
                   ((.96,.96),"right","top"), ((.045,.07),"left","bottom")]
        for position, ha, va in corners:
            text.set_position(position); text.set_ha(ha); text.set_va(va)
            box = text.get_window_extent(renderer=renderer)
            covered = ((locations[:, 0] >= box.x0) & (locations[:, 0] <= box.x1) &
                       (locations[:, 1] >= box.y0) & (locations[:, 1] <= box.y1))
            if not covered.any():
                break
        else:
            raise AssertionError("No empty corner for inset: " + ax.get_title())
    fig.canvas.draw()


def inset_corner(text):
    return ("upper " if text.get_va() == "top" else "lower ") + ("right" if text.get_ha() == "right" else "left")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metrics = read(METRICS)
    source_hashes = {str(METRICS.relative_to(ROOT)): sha(METRICS)}
    data = {v: load(v, metrics[v], source_hashes) for v in VIEWS}
    conditioned_path = PAPER / "support/correct_class_redshift_metrics.json"
    conditioned = read(conditioned_path)["conditions"]
    for view, item in data.items():
        for cls, a in item["arrays"].items():
            correct = np.array([item["answers"][t]["class"] == cls for t in a["ids"]])
            a["ids"] = [t for t, keep in zip(a["ids"], correct) if keep]
            for name in ("reference", "predicted", "residual"):
                a[name] = a[name][correct]
            expected = conditioned[view]["redshift_by_class"][cls]
            assert hashlib.sha256("\n".join(a["ids"]).encode()).hexdigest() == expected["selected_ids_sha256"]
            a["eligible"] = expected["eligible"]
            actual = regression(a["reference"], a["predicted"])
            assert actual["n"] == expected["valid"]
            assert np.isclose(actual["mae"], expected["mae"], rtol=1e-12)
            assert np.isclose(actual["nmad"], expected["nmad"], rtol=1e-12)
            assert actual["outliers"] == expected["outlier_count_gt_0.15"]
    plt.style.use(PAPER / "support/journal.mplstyle")
    main_views = ["desi_joint", "lamost_paired_joint"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.35), layout="constrained")
    for i, (ax, view, survey) in enumerate(zip(axs, main_views, ["DESI", "LAMOST"])):
        im = draw_confusion(ax, data[view]["cm"], "(%s) %s" % (chr(97 + i), survey))
        if i == 0:
            ax.set_ylabel("Reference")
    fig.colorbar(im, ax=axs, fraction=.018, pad=.025, aspect=35, label="Percentage (%)", ticks=[0,20,40,60,80,100])
    save(fig, "prediction_confusion")

    fig, axs = plt.subplots(2, 2, figsize=(7.2, 7.0), layout="constrained")
    displayed, collections, annotations = {}, [], []
    for row, cls in enumerate(("GALAXY", "QSO")):
        bounds = scatter_bounds([data[v]["arrays"][cls] for v in main_views])
        for col, (view, survey) in enumerate(zip(main_views, ["DESI", "LAMOST"])):
            a, ax = data[view]["arrays"][cls], axs[row, col]
            density, text, stats = draw_scatter(ax, a, bounds,
                "(%s) %s: %s" % (chr(97 + row * 2 + col), survey,
                                  "galaxies" if row == 0 else "quasars"), cls)
            collections.append(density)
            annotations.append((text, ax, a))
            ax.set_xlabel(r"$z_{\rm ref}$", fontsize=14)
            if col == 0:
                ax.set_ylabel(r"$z_{\rm pred}$", fontsize=14)
            displayed[view + ":" + cls] = dict(valid=len(a["reference"]), eligible=a["eligible"],
                axis_bounds=list(bounds), outliers=stats["outliers"], inliers=stats["n"]-stats["outliers"],
                grid_size=90, density_count_sum=int(density.get_array().sum()), inset_stats=stats,
                inset_corner="lower right" if cls == "GALAXY" else "upper left")
    main_count_max = density_scale(fig, collections, axs)
    verify_annotations(fig, annotations)
    for key, (text, _, _) in zip(list(displayed), annotations):
        displayed[key]["inset_corner"] = inset_corner(text)
    save(fig, "prediction_redshift_scatter")

    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), layout="constrained")
    sdss = data["sdss_spectrum"]
    im = draw_confusion(axs[0], sdss["cm"], "(a) SDSS classification", cell_font=8.5)
    axs[0].set_ylabel("Reference")
    axs[0].tick_params(axis="both", labelsize=9)
    cb = fig.colorbar(im, ax=axs[0], fraction=.025, pad=.025, ticks=[0,50,100])
    cb.ax.tick_params(which="both", direction="in", labelsize=8)
    cb.ax.set_ylabel("%", fontsize=9, labelpad=1)
    collections, annotations = [], []
    for i, cls in enumerate(("GALAXY", "QSO"), 1):
        a = sdss["arrays"][cls]
        bounds = scatter_bounds([a])
        density, text, stats = draw_scatter(axs[i], a, bounds,
            "(%s) %s" % (chr(97 + i), "Galaxies" if i == 1 else "Quasars"), cls,
            gridsize=90, stats_font=8, compact=True)
        collections.append(density)
        annotations.append((text, axs[i], a))
        axs[i].set_xlabel(r"$z_{\rm ref}$")
        axs[i].set_ylabel(r"$z_{\rm pred}$")
        axs[i].tick_params(which="both", labelsize=9)
        displayed["sdss_spectrum:" + cls] = dict(valid=len(a["reference"]), eligible=a["eligible"],
            axis_bounds=list(bounds), outliers=stats["outliers"], inliers=stats["n"]-stats["outliers"],
            grid_size=90, density_count_sum=int(density.get_array().sum()), inset_stats=stats,
            inset_corner="lower right" if cls == "GALAXY" else "upper left")
    sdss_count_max = density_scale(fig, collections, list(axs[1:]), compact=True)
    verify_annotations(fig, annotations)
    for cls, (text, _, _) in zip(("GALAXY", "QSO"), annotations):
        displayed["sdss_spectrum:"+cls]["inset_corner"] = inset_corner(text)
    save(fig, "prediction_sdss")

    paired = {}
    for survey, views in [
        ("DESI", ["desi_joint", "desi_spectrum", "desi_catalog_only"]),
        ("LAMOST", ["lamost_paired_joint", "lamost_paired_spectrum", "lamost_paired_catalog_only"]),
    ]:
        labels = data[views[0]]["labels"]
        assert all(data[v]["labels"] == labels for v in views)
        paired[survey] = {}
        for cls in ("GALAXY", "QSO"):
            ids = sorted(t for t in labels if labels[t]["class"] == cls and
                         all(data[v]["answers"][t]["redshift"] is not None and data[v]["answers"][t]["class"] == cls for v in views))
            ref = np.array([labels[t]["redshift"] for t in ids])
            item = {"common_valid": len(ids), "eligible": sum(r["class"] == cls for r in labels.values()),
                    "id_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(), "conditions": {}}
            for view, mode in zip(views, ["joint", "spectrum", "catalog_only"]):
                pred = np.array([data[view]["answers"][t]["redshift"] for t in ids])
                item["conditions"][mode] = regression(ref, pred)
            paired[survey][cls] = item
    artifact = {"date": "2026-11-12", "run": str(RUN.relative_to(ROOT)),
                "verified_views": VIEWS, "source_sha256": source_hashes,
                "classification_and_regression_recomputed": True,
                "same_object_modality_labels_checked": True,
                "regression_by_reference_class": True,
                "outliers_removed": False, "predictions_modified": False,
                "redshift_selection": "Correctly classified objects with numerical redshift predictions",
                "conditional_metrics_sha256": sha(conditioned_path),
                "paired_common_valid": paired, "scatter_panels": displayed,
                "plot_scope": "Main: DESI/LAMOST combined inputs; appendix: SDSS spectrum-only transfer",
                "display": {"style": "support/journal.mplstyle", "class_order": ["QSO","STAR","GALAXY"],
                            "matrix_annotation": "count then row percentage", "percentage_decimal_places": 2,
                            "nmad_scale": 0.001, "nmad_coefficient_decimal_places": 3, "matrix_cmap": "Blues",
                            "density_cmap": "inferno", "density_norm": "log count per hexagon",
                            "density_count_max_main": main_count_max, "density_count_max_sdss": sdss_count_max,
                            "outlier_marker": "red filled circle with black edge", "threshold": .15,
                            "boundary_formula": "z_pred=z_ref +/- 0.15*(1+z_ref)",
                            "inset_data_overlap": False, "all_valid_points_within_axes": True,
                            "cdf_removed": True, "scatter_rasterized": True, "figure_pdf_fonts_embedded": True}}
    (OUTPUT / "prediction_results_audit.json").write_text(json.dumps(artifact, indent=2) + "\n")
    print(json.dumps(displayed, indent=2))
    print("Verified 7 views; rebuilt journal-style main and SDSS appendix figures.")


if __name__ == "__main__":
    main()

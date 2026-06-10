import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = "42"
VARIANTS: dict[str, list[str]] = {
    "baseline": [],
    "with_position": ["--feature_set", "with_position"],  # A
    "repeat_decoder": ["--decoder_type", "repeat"],  # B
    "wide_bottleneck": ["--latent_size", "16"],  # C
    "no_derivatives": ["--feature_set", "no_derivatives"],  # D
}


def run_variant(name: str, extra: list[str]) -> dict | None:
    out_model = os.path.join("models", "ablation", name)
    out_res = os.path.join("results", "ablation", name)
    cmd = [
        sys.executable,
        os.path.join("code", "main.py"),
        "--seed",
        SEED,
        "--model_dir",
        out_model,
        "--results_dir",
        out_res,
        *extra,
    ]

    result = subprocess.run(cmd, cwd=REPO)
    if result.returncode != 0:
        print(f"[FAILED] {name} (exit {result.returncode})", flush=True)
        return None

    with open(os.path.join(REPO, out_res, "h7_results.json")) as f:
        return json.load(f)


def main() -> None:
    rows: dict[str, dict] = {}
    for name, extra in VARIANTS.items():
        res = run_variant(name, extra)
        if res is not None:
            rows[name] = res

    os.makedirs(os.path.join(REPO, "results", "ablation"), exist_ok=True)
    with open(os.path.join(REPO, "results", "ablation", "summary.json"), "w") as f:
        json.dump(rows, f, indent=2)

    hdr = f"{'variant':<18}{'ROC-AUC':>9}{'PR-AUC':>9}{'F1':>8}{'Prec':>8}{'Rec':>8}"
    print(f"\n\n{'#' * 60}\nABLATION SUMMARY (seed {SEED})\n{'#' * 60}")
    print(hdr)
    print("-" * len(hdr))
    for name, m in rows.items():
        print(
            f"{name:<18}{m['roc_auc']:>9.4f}{m['pr_auc']:>9.4f}"
            f"{m['f1']:>8.4f}{m['precision']:>8.4f}{m['recall']:>8.4f}"
        )


if __name__ == "__main__":
    main()

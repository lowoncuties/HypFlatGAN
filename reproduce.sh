#!/usr/bin/env bash
# Rebuild the paper's quantitative results on CPU, outside the checkout.
set -euo pipefail

if [[ $# != 1 || ! -d $1 ]]; then
    echo "Usage: bash reproduce.sh DIRECTORY_WITH_RELEASE_ARCHIVES" >&2
    exit 2
fi
command -v uv >/dev/null || { echo "Install uv before running the replay. See README.md." >&2; exit 2; }
unset CDPATH
inputs=$(cd "$1" && pwd)
repo=$(cd "$(dirname "$0")" && pwd)
cd "$repo"
(cd "$inputs" && sha256sum -c "$repo/data/archives.sha256")

work=$(realpath "$(mktemp -d)")
trap 'rm -rf -- "$work"' EXIT
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 MPLBACKEND=Agg MPLCONFIGDIR="$work/mpl"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH HGC_METRICS
run=(uv run --quiet --isolated)
core=("${run[@]}" --python 3.11.16 --with-requirements "$repo/requirements-analysis.txt" python)
transfer=("${run[@]}" --python 3.11.11 --with numpy==2.0.2 --with pandas==2.2.3 python)
torch=("${run[@]}" --python 3.11.11 --index https://download.pytorch.org/whl/cpu --with torch==2.4.0+cpu --with numpy==2.0.2 python)
render=("${run[@]}" --python 3.13.7 --with-requirements "$repo/transfer/paper/requirements.txt" python)

echo "Checking JSRT, the tuning split and numerical comparisons"
tar -xzf "$inputs/verification_inputs.tar.gz" -C "$work"
"${core[@]}" analysis/euclidean_baselines/make_tuning_split.py "$work/split.parquet"
cmp data/manifests/jsrt_bone/a10_lr_tuning_fold0_v1.parquet "$work/split.parquet"
"${core[@]}" analysis/euclidean_baselines/select_learning_rate.py
(cd transfer/code && "${core[@]}" -m validation.gate_analysis --runs "$work/jsrt/runs" --output "$work/check")
diff -qr transfer/results/implementation_check "$work/check"
"${core[@]}" analysis/reduction/summarize.py "$work/reduction" > "$work/reduction.csv"
diff -u results/reduction.csv "$work/reduction.csv"
for digits in 60 120; do
    "${core[@]}" analysis/reduction/mp_validation.py "$digits" > "$work/mp.json"
    diff -u "results/reduction_$digits.json" "$work/mp.json"
done
"${torch[@]}" transfer/pilot/check_innorm_absorption.py > "$work/absorption.json"
diff -u transfer/pilot/check_innorm_absorption.json "$work/absorption.json"

echo "Rebuilding the transfer analysis and all-seeds sensitivity analysis"
tar -xzf "$inputs/transfer_run_tables.tar.gz" -C "$work"
runs="$work/transfer_run_tables"
(cd "$runs" && sha256sum --quiet -c "$repo/transfer/results/transfer_run_tables_SHA256SUMS.txt")
cmp "$runs/lr_selection.csv" transfer/results/lr_selection.csv
cmp "$runs/timing_benchmark.csv" transfer/results/timing_benchmark.csv
predictions=(--predictions transfer/pilot/predictions_v1.csv --predictions-addendum transfer/pilot/predictions_v1_addendum1.csv)
fixed=transfer/pilot/analyse_pilot.py
"${transfer[@]}" "$fixed" analyse --runs "$runs" --out "$work/fixed" "${predictions[@]}"
"${transfer[@]}" transfer/pilot/sensitivity_all_seeds.py --script "$fixed" --runs "$runs" --out "$work/all" "${predictions[@]}"
check_transfer() {
    local generated=$1 expected=$2
    (cd "$generated" && sha256sum --quiet -c "$expected/SHA256SUMS.txt")
    diff -qr --exclude=T8_diagnostics.csv --exclude=SHA256SUMS.txt "$expected" "$generated"
}
check_transfer "$work/fixed" "$repo/transfer/results/fixed_analysis"
check_transfer "$work/all" "$repo/transfer/results/all_seeds_sensitivity"
"${render[@]}" transfer/paper/make_transfer_results.py --analysis "$work/fixed" --timing "$runs/timing_benchmark.csv" --out "$work/paper"
"${render[@]}" transfer/paper/make_transfer_sensitivity.py --fixed "$work/fixed" --all-seeds "$work/all" --out "$work/paper"
diff -qr --exclude='*.py' --exclude='__pycache__' --exclude=requirements.txt transfer/paper "$work/paper"

# The core scripts write beside their inputs. Rebuild the tables and figures in a fresh tree.
echo "Rebuilding the core statistics, tables and figures"
mkdir -p "$work/data/metrics" "$work/tables" "$work/figures/out"
tar -xf "$inputs/per_run_test_metrics.tar" -C "$work/data/metrics"
tar -xf "$inputs/per_run_test_metrics_ct_downscaling.tar" -C "$work/data/metrics"
(cd "$work/data/metrics" && sha256sum --quiet -c "$repo/data/metrics_SHA256SUMS.txt")
# Copy the archived observations and code only. A skipped analysis must leave a missing file.
mapfile -t observations < data/analysis_inputs.txt
cp --parents -t "$work" "${observations[@]}"
find analysis -name '*.py' -exec cp --parents -t "$work" {} +
mkdir "$work/results"
cp -R results/{original_comparison,euclidean_baselines} "$work/results/"
cp data/metrics_SHA256SUMS.txt "$work/data/"
cp figures/*.py "$work/figures/"
"${core[@]}" "$work/analysis/reproduce_paper.py" --quiet
diff -qr --exclude='__pycache__' --exclude=README.md analysis "$work/analysis"
diff -qr tables "$work/tables"
diff -qr figures/out "$work/figures/out"
echo "The core, transfer, JSRT and reduction results match the reference files."

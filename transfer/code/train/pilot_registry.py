"""Registries, learning-rate selection and registered configurations of the pilot queue.

``python -m train.pilot_registry <command> --root <queue root> ...``; the queue root holds

``runs/``                       the run root of the analysis: ``run_registry.csv``, ``evaluation_registry.csv``,
                                ``lr_selection.csv``, ``timing_benchmark.csv`` and ``<dataset>/<arm>/seed<seed>/``
``tuning/<dataset>/<arm>/lr<m>/``   the tuning runs
``bench/<card>/<dataset>__<arm>/``  the timing benchmark
``registered/<run id>.yaml``    the configurations the queue runs, written by ``register``
``lr_selected.csv``, ``tuning_extension_ids.txt``, ``skip_ids.txt``, ``REGISTERED``

Commands

``init``       writes the run registry by the frozen analysis script (``plan``: 200 rows, status ``planned``), adds
               the column ``config_sha256``, and writes the evaluation registry (see ``items``); with ``--smoke``
               files, the five runs of an arm that failed its smoke training on a dataset become ``invalid`` with
               that reason; with ``--drop DATASET=REASON`` all runs of a dataset do (a set dropped by a dated
               addendum); the benchmark and tuning jobs of such arms are listed in ``skip_ids.txt``
``items``      writes the rows of the evaluation registry that are known before a run exists, and keeps the others:
               an external test set is ``available`` if the run configurations evaluate it and its manifest
               exists (the reason holds the manifest's SHA-256); a task-relevant measure is ``available`` if the
               feasibility record of the data track (``--feasibility``, ``pilot/task_feasibility/summary.json``)
               meets the rule of the protocol's section 5 for the test set, with its structure list, and
               ``not_available`` otherwise; ``--tool ITEM=TEXT`` adds the tool and version to an available row;
               ``--item ITEM=STATUS=REASON`` records a decision that replaces a row.  An ``available`` item makes
               the analysis ask for its tables
``select``     reads the scores of the finished tuning runs, writes ``runs/lr_selection.csv``, and applies the
               rule of the protocol (section 6): per dataset and arm family the candidate with the highest mean
               score over the family's two arms, ties to the smaller rate; if the selected candidate is 0.3 or 3
               the further candidate (0.1 or 10) is requested for both arms (``tuning_extension_ids.txt``) and
               the rule is applied once more when those runs are scored.  A tuning run that failed scores
               minus infinity.  Prints ``EXTENSION``, ``SELECTED`` or ``WAITING``
``register``   after ``SELECTED``: writes the 200 configurations with the selected multipliers and their hashes
               into the run registry, then the marker ``REGISTERED``.  A run starts only from this file and hash
``set``        the queue's record of a finished run: ``completed``, or ``invalid`` with a reason
``verify``     exit code 0 if the registered configuration of a run has the hash in the run registry
``collect``    assembles ``runs/timing_benchmark.csv`` from the benchmark outputs and sets the produced items
               that exist to ``available`` (``diagnostics``, ``lr_selection``, ``timing_benchmark``)
``status``     counts per status; ``--id`` prints the status of one run

The run registry is written under a lock directory, so workers on several servers can record results.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

from .config import load_config

ANALYSIS_SHA256 = "dfeb3399561c1d6dfdb536de3249cc567a589555982b38fa31e91284b796e254"  # WORKPLAN_pilot.md, entry of 25 Nov 2026
REGISTRY_COLUMNS = ("train_dataset", "arm", "seed", "config_sha256", "status", "reason")
LOCK_SECONDS = 600


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_analysis(path: Path):
    """The frozen analysis script as a module, after its hash is checked."""

    if sha256_file(path) != ANALYSIS_SHA256:
        raise SystemExit(f"{path} is not the analysis script fixed with the protocol")
    spec = importlib.util.spec_from_file_location("analyse_pilot_frozen", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class Lock:
    """A directory as a lock on the shared storage; a lock older than ten minutes is taken over."""

    def __init__(self, root: Path) -> None:
        self.path = root / ".registry_lock"

    def __enter__(self) -> "Lock":
        while True:
            try:
                self.path.mkdir()
                return self
            except FileExistsError:
                try:
                    if time.time() - self.path.stat().st_mtime > LOCK_SECONDS:
                        self.path.rmdir()
                        continue
                except FileNotFoundError:
                    continue
                time.sleep(0.5)

    def __exit__(self, *exc) -> None:
        self.path.rmdir()


def read_registry(runs: Path) -> pd.DataFrame:
    return pd.read_csv(runs / "run_registry.csv", dtype=str, keep_default_na=False)


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _mark(frame: pd.DataFrame, hit: pd.Series, status: str, reason: str) -> None:
    frame.loc[hit, "status"] = status
    frame.loc[hit, "reason"] = reason


# ------------------------------------------------------------------------------------------------ init
def init(root: Path, analysis_script: Path, smoke_files: list[Path], dropped: dict[str, str], feasibility: Path | None = None,
         tools: dict[str, str] | None = None, decisions: dict[str, tuple[str, str]] | None = None) -> None:
    tools, decisions = tools or {}, decisions or {}
    analysis = load_analysis(analysis_script)
    runs = root / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    registry_path = runs / "run_registry.csv"
    if registry_path.is_file():
        raise SystemExit(f"{registry_path} exists; the registry is written once")
    subprocess.run([sys.executable, str(analysis_script), "plan", "--out", str(registry_path)], check=True)
    frame = pd.read_csv(registry_path, dtype=str, keep_default_na=False)
    frame.insert(3, "config_sha256", "")
    for path in smoke_files:
        for entry in json.loads(path.read_text())["results"]:
            if not entry.get("smoke", {}).get("passed", False):
                hit = (frame["train_dataset"] == entry["dataset"]) & (frame["arm"] == entry["arm"])
                _mark(frame, hit, "invalid", f"smoke training failed on this dataset ({path.name})")
    for dataset, reason in dropped.items():
        _mark(frame, frame["train_dataset"] == dataset, "invalid", reason)
    write_csv(frame[list(REGISTRY_COLUMNS)], registry_path)
    # benchmark and tuning jobs of arms that are not run on a dataset are not run either
    from validation.make_pilot_configs import LR_CANDIDATES, LR_EXTENSION, tuning_id

    skip = []
    for (dataset, arm), group in frame.groupby(["train_dataset", "arm"], sort=False):
        if (group["status"] == "invalid").all():
            skip.append(f"bench__{dataset}__{arm}")
            skip += [f"tune__{tuning_id(dataset, arm, multiplier)}" for multiplier in LR_CANDIDATES + LR_EXTENSION]
    (root / "skip_ids.txt").write_text("".join(f"{name}\n" for name in skip))
    items = write_items(root, analysis, feasibility, tools, decisions)
    print(f"{len(frame)} runs registered as planned ({int((frame['status'] == 'invalid').sum())} invalid); {len(items)} evaluation items")


# ------------------------------------------------------------------------------------------------ evaluation items
RADIOGRAPH_BONE_IMAGE = {"ct2xr_bone": "the dataset's bone component"}  # protocol, section 5; the other sets: radiograph minus reference
NO_TASK_MEASURE = ("lodopab_ct_external", "fastmri_knee_external")  # protocol, section 5


def task_item(name: str, summary: dict | None, source: str) -> tuple[str, str]:
    """Status and reason of the task-relevant measure of a test set, by the rule of the protocol's section 5."""

    if name in NO_TASK_MEASURE:
        return "not_available", "no task-relevant measure is planned on this test set (protocol, section 5)"
    if summary is None:
        return "not_available", "feasibility check of protocol section 5 not recorded"
    if name in summary:  # CT and MRI: masks of a public model
        entry = summary[name]
        checks = [entry] if "criteria_met" in entry else [value for value in entry.values() if isinstance(value, dict) and "criteria_met" in value]
        structures = sorted({structure for check in checks for structure in check["structures_kept"]})
        if entry.get("model_ran_on_all_reference_volumes") and checks and all(check["criteria_met"] for check in checks):
            versions = "; ".join(f"{key} {value}" for key, value in sorted(entry.get("versions", {}).items()))
            return "available", f"feasible by the rule of protocol section 5 ({source}); structures: {', '.join(structures)}" + (f"; {versions}" if versions else "")
        return "not_available", f"feasibility criterion of protocol section 5 not met ({source})"
    bone_image = RADIOGRAPH_BONE_IMAGE.get(name, "clean radiograph minus reference")
    entries = [entry for entry in summary.get("radiographs", []) if entry["set"] == name and entry["bone_image"] == bone_image]
    if len(entries) != 1:
        return "not_available", f"no feasibility record for this test set ({source})"
    entry = entries[0]
    scores = f"input at the trained level {entry['score_of_the_input_trained']:.3f}, at the hardest level {entry['score_of_the_input_hardest']:.3f}"
    if entry["criteria_met"]:
        return "available", f"feasible by the rule of protocol section 5 ({source}); bone image: {bone_image}; {scores}"
    return "not_available", f"feasibility criterion of protocol section 5 not met: the inputs at the hardest level do not score lower than at the trained level ({scores}; {source})"


def write_items(root: Path, analysis, feasibility: Path | None, tools: dict[str, str], decisions: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """Write the evaluation registry: external sets and task measures as known now, the produced items as they are."""

    from validation.make_pilot_configs import EXTERNAL, PREPARED

    path = root / "runs" / "evaluation_registry.csv"
    previous = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("item") if path.is_file() else None
    summary = json.loads(Path(feasibility).read_text()) if feasibility else None
    source = f"{Path(feasibility).name}, SHA-256 {sha256_file(feasibility)[:16]}" if feasibility else ""
    rows = []
    for item in analysis.OPTIONAL_ITEMS:
        kind, _, name = item.partition(":")
        if kind == "external":
            manifest = Path(f"{PREPARED}/{name}/manifests/{name}_test.parquet")
            if EXTERNAL[name]["state"] != "prepared":
                status, reason = "not_available", f"not in the run configurations (state: {EXTERNAL[name]['state']})"
            elif not manifest.is_file():
                status, reason = "not_available", f"manifest not found: {manifest}"
            else:
                status, reason = "available", f"evaluated by every run of {EXTERNAL[name]['train_dataset']}; test manifest SHA-256 {sha256_file(manifest)}"
        elif kind == "task":
            status, reason = task_item(name, summary, source)
            if status == "available" and item in tools:
                reason += f"; tool: {tools[item]}"
        elif previous is not None and item in previous.index:
            status, reason = previous.loc[item, "status"], previous.loc[item, "reason"]
        else:
            status, reason = "not_available", "not produced yet"
        if item in decisions:
            status, reason = decisions[item]
        if status not in ("available", "not_available") or (status == "not_available" and not reason.strip()):
            raise SystemExit(f"{item}: status is 'available', or 'not_available' with a reason")
        rows.append({"item": item, "status": status, "reason": reason})
    unknown = (set(tools) | set(decisions)) - set(analysis.OPTIONAL_ITEMS)
    if unknown:
        raise SystemExit(f"not an evaluation item: {sorted(unknown)}")
    items = pd.DataFrame(rows)
    write_csv(items, path)
    return items


# ------------------------------------------------------------------------------------------------ learning rate
def tuning_scores(root: Path) -> pd.DataFrame:
    """One row per finished tuning run.  A tuning run that failed (marker ``FAILED``) scores minus infinity."""

    rows = []
    for folder in sorted(path for path in (root / "tuning").glob("*/*/lr*") if path.is_dir()):
        dataset, arm, multiplier = folder.parts[-3], folder.parts[-2], float(folder.name.removeprefix("lr"))
        if (folder / "validation_score.json").is_file():
            score = json.loads((folder / "validation_score.json").read_text())
            rows.append({"train_dataset": dataset, "arm": arm, "multiplier": multiplier,
                         "validation_psnr_db": float(score["validation_psnr_db"]), "gpu_hours": float(score["gpu_hours"])})
        elif (folder / "FAILED").is_file():
            record = json.loads((folder / "run.json").read_text()) if (folder / "run.json").is_file() else {}
            rows.append({"train_dataset": dataset, "arm": arm, "multiplier": multiplier, "validation_psnr_db": float("-inf"),
                         "gpu_hours": float(record.get("training_gpu_hours") or 0.0)})
    return pd.DataFrame(rows, columns=["train_dataset", "arm", "multiplier", "validation_psnr_db", "gpu_hours"])


def select(root: Path, analysis_script: Path) -> str:
    """Apply the selection rule to the scored tuning runs; returns ``WAITING``, ``EXTENSION`` or ``SELECTED``."""

    from validation.make_pilot_configs import DATASETS, tuning_id

    analysis = load_analysis(analysis_script)
    registry = read_registry(root / "runs")
    scores = tuning_scores(root)
    extension_path = root / "tuning_extension_ids.txt"
    requested = set(extension_path.read_text().split()) if extension_path.is_file() else set()
    selected, extension = [], []
    for dataset in DATASETS:
        for family, arms in analysis.LR_FAMILIES.items():
            # an arm whose five runs are invalid before the start (smoke, dropped dataset) is not tuned
            active = [arm for arm in arms if (registry[(registry["train_dataset"] == dataset) & (registry["arm"] == arm)]["status"] != "invalid").any()]
            if not active:
                continue
            group = scores[(scores["train_dataset"] == dataset) & (scores["arm"].isin(active))]

            def complete(candidates) -> bool:
                return all(((group["arm"] == arm) & (group["multiplier"] == m)).any() for arm in active for m in candidates)

            if not complete(analysis.LR_CANDIDATES):
                return "WAITING"
            core = group[group["multiplier"].isin(analysis.LR_CANDIDATES)]
            chosen = analysis.selected_multiplier(core)
            if chosen in analysis.LR_EXTENSION:
                further = analysis.LR_EXTENSION[chosen]
                ids = [f"tune__{tuning_id(dataset, arm, further)}" for arm in active]
                extension += ids
                if not set(ids) <= requested:
                    continue  # requested below; selected at the next call
                if not complete((further,)):
                    return "WAITING"
                chosen = analysis.selected_multiplier(group[group["multiplier"].isin(analysis.LR_CANDIDATES + (further,))])
            selected.append({"train_dataset": dataset, "family": family, "arms": " ".join(active), "multiplier": chosen})
    write_csv(scores, root / "runs" / "lr_selection.csv")
    if set(extension) - requested:
        extension_path.write_text("\n".join(sorted(set(extension) | requested)) + "\n")
        return "EXTENSION"
    write_csv(pd.DataFrame(selected), root / "lr_selected.csv")
    return "SELECTED"


def register(root: Path) -> None:
    from validation.make_pilot_configs import run_config, run_id

    selection = pd.read_csv(root / "lr_selected.csv")
    multiplier = {(row.train_dataset, arm): float(row.multiplier) for row in selection.itertuples() for arm in row.arms.split()}
    directory = root / "registered"
    directory.mkdir(exist_ok=True)
    with Lock(root):
        frame = read_registry(root / "runs")
        missing = []
        for index, row in frame.iterrows():
            if row["status"] == "invalid":
                continue
            dataset, arm, seed = row["train_dataset"], row["arm"], int(row["seed"])
            content = run_config(dataset, arm, seed, multiplier[(dataset, arm)])
            missing += [path for path in [content["data"]["train_manifest"]] + [entry["manifest"] for entry in content["pilot"]["test_sets"]]
                        if not Path(path).is_file()]
            path = directory / f"{run_id(dataset, arm, seed)}.yaml"
            path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
            frame.loc[index, "config_sha256"] = load_config(path).hash()
        if missing:
            raise SystemExit("manifests of registered runs are missing; prepare the data or drop the dataset by addendum:\n  "
                             + "\n  ".join(sorted(set(missing))))
        write_csv(frame[list(REGISTRY_COLUMNS)], root / "runs" / "run_registry.csv")
    (root / "REGISTERED").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()))
    print(f"registered {int((frame['config_sha256'] != '').sum())} configurations")


# ------------------------------------------------------------------------------------------------ queue records
def set_status(root: Path, dataset: str, arm: str, seed: int, status: str, reason: str) -> None:
    if status not in ("completed", "invalid") or (status == "invalid" and not reason.strip()):
        raise SystemExit("status is 'completed', or 'invalid' with a reason")
    with Lock(root):
        frame = read_registry(root / "runs")
        hit = (frame["train_dataset"] == dataset) & (frame["arm"] == arm) & (frame["seed"] == str(seed))
        if int(hit.sum()) != 1:
            raise SystemExit(f"run not in the registry: {dataset} {arm} {seed}")
        if status == "completed":
            record = json.loads((root / "runs" / dataset / arm / f"seed{seed}" / "run.json").read_text())
            if record["config_sha256"] != frame.loc[hit, "config_sha256"].iloc[0]:
                raise SystemExit("the run did not use its registered configuration")
        _mark(frame, hit, status, reason)
        write_csv(frame[list(REGISTRY_COLUMNS)], root / "runs" / "run_registry.csv")


def verify(root: Path, run: str) -> bool:
    """True if the registered configuration of a run has the hash the run registry holds for it."""

    dataset, arm, seed = run.split("__")
    frame = read_registry(root / "runs")
    hit = frame[(frame["train_dataset"] == dataset) & (frame["arm"] == arm) & (frame["seed"] == seed.removeprefix("seed"))]
    path = root / "registered" / f"{run}.yaml"
    return len(hit) == 1 and path.is_file() and hit["config_sha256"].iloc[0] != "" and load_config(path).hash() == hit["config_sha256"].iloc[0]


def collect(root: Path, analysis_script: Path) -> None:
    load_analysis(analysis_script)  # the registries belong to the fixed analysis script
    runs = root / "runs"
    bench = [pd.read_csv(path) for path in sorted((root / "bench").glob("*/*/timing_benchmark.csv"))]
    if bench:
        write_csv(pd.concat(bench, ignore_index=True), runs / "timing_benchmark.csv")
    with Lock(root):
        registry = read_registry(runs)
        completed = registry[registry["status"] == "completed"]
        folders = [runs / row.train_dataset / row.arm / f"seed{row.seed}" for row in completed.itertuples()]
        items = pd.read_csv(runs / "evaluation_registry.csv", dtype=str, keep_default_na=False).set_index("item")

        def available(item: str) -> None:
            items.loc[item, ["status", "reason"]] = ["available", ""]

        if folders and all((folder / "diagnostics.csv").is_file() for folder in folders):
            available("diagnostics")
        for name in ("lr_selection", "timing_benchmark"):
            if (runs / f"{name}.csv").is_file():
                available(name)
        write_csv(items.reset_index(), runs / "evaluation_registry.csv")
    print(items["status"].value_counts().to_string())


def status(root: Path, run: str | None) -> None:
    frame = read_registry(root / "runs")
    if run is None:
        print(" ".join(f"{name}={count}" for name, count in frame["status"].value_counts().items()))
        return
    dataset, arm, seed = run.split("__")
    hit = frame[(frame["train_dataset"] == dataset) & (frame["arm"] == arm) & (frame["seed"] == seed.removeprefix("seed"))]
    print(hit["status"].iloc[0] if len(hit) == 1 else "unknown")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "items", "select", "register", "set", "verify", "collect", "status"):
        command = commands.add_parser(name)
        command.add_argument("--root", required=True, type=Path)
        if name in ("init", "items", "select", "collect"):
            command.add_argument("--analysis-script", required=True, type=Path)
        if name == "init":
            command.add_argument("--smoke", nargs="*", default=[], type=Path)
            command.add_argument("--drop", nargs="*", default=[], help="DATASET=REASON")
        if name in ("init", "items"):
            command.add_argument("--feasibility", default=None, type=Path, help="feasibility summary of the task-relevant measures")
            command.add_argument("--tool", nargs="*", default=[], help="ITEM=TEXT, tool and version of an available task measure")
            command.add_argument("--item", nargs="*", default=[], help="ITEM=STATUS=REASON, a recorded decision that replaces a row")
        if name == "set":
            command.add_argument("--id", required=True, help="<dataset>__<arm>__seed<seed>")
            command.add_argument("--status", required=True)
            command.add_argument("--reason", default="")
        if name == "status":
            command.add_argument("--id", default=None)
        if name == "verify":
            command.add_argument("--id", required=True)
    arguments = parser.parse_args()
    if arguments.command in ("init", "items"):
        tools = dict(entry.split("=", 1) for entry in arguments.tool)
        decisions = {item: (status, reason) for item, status, reason in (entry.split("=", 2) for entry in arguments.item)}
    if arguments.command == "init":
        init(arguments.root, arguments.analysis_script, arguments.smoke, dict(entry.split("=", 1) for entry in arguments.drop),
             arguments.feasibility, tools, decisions)
    elif arguments.command == "items":
        items = write_items(arguments.root, load_analysis(arguments.analysis_script), arguments.feasibility, tools, decisions)
        print(items.to_string(index=False))
    elif arguments.command == "select":
        print(select(arguments.root, arguments.analysis_script))
    elif arguments.command == "register":
        register(arguments.root)
    elif arguments.command == "set":
        dataset, arm, seed = arguments.id.split("__")
        set_status(arguments.root, dataset, arm, int(seed.removeprefix("seed")), arguments.status, arguments.reason)
    elif arguments.command == "verify":
        sys.exit(0 if verify(arguments.root, arguments.id) else 1)
    elif arguments.command == "collect":
        collect(arguments.root, arguments.analysis_script)
    else:
        status(arguments.root, arguments.id)


if __name__ == "__main__":
    main()

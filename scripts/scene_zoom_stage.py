"""Logical-shard preserving execution windows and one monitored GPU lease per worker."""
from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from contextlib import contextmanager

from scripts import prepare_scene_zoom_shards as sr

EXECUTION_FILENAME = "execution-plan.json"


def _journal(path):
    from refinement.generation_state import SampleJournal
    journal_path = Path(path).parent / "sample-journal.jsonl"
    return SampleJournal(journal_path).read() if journal_path.exists() else []


@contextmanager
def _exclusive(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Stage execution already owned: {path}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _identity(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _expected(plan, views):
    zoom = float(plan["zoom"])
    grid = int(round(zoom))
    return {sr._expected_sample_id(view, zoom, row, col)
            for view in views for row in range(grid) for col in range(grid)}


def _previous(plan):
    if not plan.get("previous_supervision"):
        return {}
    payload = sr._load_json(plan["previous_supervision"])
    levels = {}
    seen = set()
    for level in payload["levels"]:
        zoom = float(level["zoom_factor"])
        if zoom == float(plan["zoom"]) or zoom in levels:
            raise ValueError("Previous supervision contains a repeated or current level")
        samples = {}
        for sample in level["samples"]:
            sample_id = str(sample["sample_id"])
            if sample_id in seen or float(sample["zoom_factor"]) != zoom:
                raise ValueError("Previous supervision repeats or misplaces a carried target")
            seen.add(sample_id)
            samples[sample_id] = sample
        levels[zoom] = samples
    return levels


def _validate_manifest(plan, path, views, *, complete):
    """Check exact target scope, full context, immutable parents and carried targets."""
    payload = sr._load_json(path)
    if (payload.get("kind") != sr.SCENE_ZOOM_KIND
            or payload.get("schema_version") != 1
            or not sr._same_path(payload.get("base_checkpoint"), plan["checkpoint"])):
        raise ValueError(f"Foreign supervision manifest: {path}")
    progressive = payload.get("progressive", {})
    parent = progressive.get("parent_checkpoint") or {}
    if (progressive.get("enabled") is not True
            or progressive.get("render_rgb_contract") != sr.PROGRESSIVE_RGB_CONTRACT
            or not sr._same_path(parent.get("path"), plan.get("parent_checkpoint"))):
        raise ValueError(f"Conflicting progressive parent/contract: {path}")
    entries = payload.get("views", [])
    ids = [str(entry["id"]) for entry in entries]
    replay = {str(entry["id"]) for entry in entries
              if entry.get("source_stage") == sr.REAL_REPLAY_STAGE}
    if (len(ids) != len(set(ids)) or not replay
            or set(ids) - replay != set(plan["view_ids"])):
        raise ValueError(f"Manifest does not retain the exact global teacher/replay pool: {path}")
    for entry in entries:
        for key in ("image_path", "mask_path"):
            artifact = entry.get(key)
            if (key == "image_path" and not artifact) or (artifact and not Path(artifact).is_file()):
                raise ValueError(f"Missing global view evidence {key}: {entry['id']}")
    allowed = _expected(plan, views)
    previous = _previous(plan)
    carried = {}
    targets = {}
    levels_seen = set()
    for level in payload.get("levels", []):
        zoom = float(level["zoom_factor"])
        if zoom in levels_seen:
            raise ValueError(f"Duplicate level in {path}: {zoom}")
        levels_seen.add(zoom)
        samples = level.get("samples")
        if not isinstance(samples, list):
            raise ValueError(f"Invalid target list: {path}")
        for sample in samples:
            sample_id = str(sample["sample_id"])
            if float(sample["zoom_factor"]) != zoom:
                raise ValueError(f"Target in wrong zoom level: {sample_id}")
            if zoom == float(plan["zoom"]):
                expected_id = sr._expected_sample_id(str(sample["view_id"]), zoom,
                                                      int(sample["tile_row"]), int(sample["tile_col"]))
                if sample_id not in allowed or sample_id != expected_id or sample_id in targets:
                    raise ValueError(f"Duplicate or unplanned target: {sample_id}")
                targets[sample_id] = sample
            elif zoom in previous:
                if sample_id in carried or previous[zoom].get(sample_id) != sample:
                    raise ValueError(f"Conflicting/repeated carried target: {sample_id}")
                carried[sample_id] = sample
            else:
                raise ValueError(f"Unplanned zoom level in {path}: {zoom}")
            for key in ("image_path", "lr_image_path"):
                artifact = sample.get(key)
                if (key == "image_path" and not artifact) or (artifact and not Path(artifact).is_file()):
                    raise ValueError(f"Missing target artifact {key}: {sample_id}")
    journal_targets = {}
    for record in _journal(path):
        sample = record["sample"]
        sample_id = str(sample["sample_id"])
        zoom = float(record["zoom_factor"])
        if (zoom != float(plan["zoom"]) or float(sample["zoom_factor"]) != zoom
                or sample_id not in allowed
                or sample_id != sr._expected_sample_id(str(sample["view_id"]), zoom,
                                                       int(sample["tile_row"]), int(sample["tile_col"]))
                or (sample_id in targets and targets[sample_id] != sample)
                or (sample_id in journal_targets and journal_targets[sample_id] != sample)):
            raise ValueError(f"Conflicting or unplanned journal target: {sample_id}")
        for key in ("image_path", "lr_image_path"):
            artifact = sample.get(key)
            if (key == "image_path" and not artifact) or (artifact and not Path(artifact).is_file()):
                raise ValueError(f"Missing journal target artifact {key}: {sample_id}")
        journal_targets[sample_id] = sample
    expected_carried = {key for samples in previous.values() for key in samples}
    if set(carried) != expected_carried or levels_seen - {float(plan["zoom"])} != set(previous):
        raise ValueError(f"Incomplete carried levels in {path}")
    if complete and set(targets) != allowed:
        raise ValueError(f"Incomplete window/shard targets in {path}: {len(targets)}/{len(allowed)}")
    return payload, targets


class _CompletedValidation:
    """One scientific-plan context, never shared between stages or invocations."""

    def __init__(self, plan):
        self.plan = plan
        self.validate = None
        self.replay = None

    def check(self, window, payload):
        from scripts.prepare_scene_zoom import build_parser, config_from_args
        from refinement.scene_zoom import make_completed_supervision_validator
        replay = {str(entry["id"]): entry for entry in payload["views"]
                  if entry.get("source_stage") == sr.REAL_REPLAY_STAGE}
        if self.validate is None:
            cfg = config_from_args(build_parser().parse_args(_window_command(self.plan, window)[3:]))
            self.validate = make_completed_supervision_validator(cfg, payload["views"])
            self.replay = replay
        else:
            if set(replay) != set(self.replay):
                raise ValueError("Completed supervision changed the global real replay pool")
            for view_id, entry in replay.items():
                sr._merge_view_entries(view_id, [self.replay[view_id], entry])
        restored = self.validate(payload, window["views"])
        expected = len(_expected(self.plan, window["views"]))
        if restored != expected:
            raise ValueError(f"Completed supervision restores only {restored}/{expected} targets: {window['id']}")


def _complete_shards(plan, plan_path, validator):
    complete = set()
    for shard in plan["shards"]:
        directory = Path(shard["output_dir"])
        manifest = directory / sr.MANIFEST_FILENAME
        summary = directory / sr.SUMMARY_FILENAME
        if not manifest.exists():
            if _journal(manifest):
                raise ValueError(f"Sample journal exists without its canonical manifest: {manifest}")
            if summary.exists():
                raise ValueError(f"Logical summary exists without its manifest: {summary}")
            continue
        payload, targets = _validate_manifest(plan, manifest, shard["views"], complete=False)
        if summary.exists() and set(targets) == _expected(plan, shard["views"]):
            validator.check(shard, payload)
            sr.merge_shards(plan_path, selected_shards=[shard["id"]], validate_only=True)
            complete.add(shard["id"])
    return complete


def _check_monitors(stage_dir):
    """Never reinterpret a failed/active old logical job as fresh window work."""
    directory = Path(stage_dir)
    attempt_path = directory / "window-attempt.json"
    if attempt_path.exists() and sr._load_json(attempt_path).get("status") != "completed":
        raise ValueError(f"Previous stage attempt is unfinished/failed: {attempt_path}; use a fresh --state-dir deliberately")
    for status_path in sorted(directory.glob("*/status.json")):
        status = sr._load_json(status_path)
        phase = status.get("phase")
        if phase not in ("waiting", "completed"):
            raise ValueError(f"Monitor {status_path} is {phase!r}; use a fresh --state-dir deliberately")
        with _exclusive(status_path.parent / "watcher.lock"):
            pass
    _check_live_monitors(directory)


def _check_live_monitors(directory):
    for lock_path in Path(directory).glob("*/watcher.lock"):
        with _exclusive(lock_path):
            pass


def _execution_plan(plan, plan_path, complete, worker_count, window_views):
    if type(window_views) is not int or not 1 <= window_views <= 60:
        raise ValueError("window_views must be an integer in [1, 60]")
    views = [str(view) for shard in plan["shards"] for view in shard["views"]]
    if (len(views) != len(set(views)) or set(views) != set(plan["view_ids"])
            or len(plan["view_ids"]) != len(set(plan["view_ids"]))
            or len({shard["id"] for shard in plan["shards"]}) != len(plan["shards"])):
        raise ValueError("Logical plan must cover every teacher view exactly once")
    pending = [view for shard in plan["shards"] if shard["id"] not in complete for view in shard["views"]]
    windows = []
    for start in range(0, len(pending), window_views):
        selected = pending[start:start + window_views]
        window_id = f"window_{len(windows):04d}"
        windows.append({"id": window_id, "views": selected,
                        "output_dir": str(Path(plan["output_dir"]) / "windows" / window_id)})
    count = min(worker_count, len(windows))
    workers = [{"id": f"worker_{index:02d}",
                "windows": [window["id"] for window in windows[index::count]],
                "result": str(Path(plan["output_dir"]) / "windows" / f"worker_{index:02d}.json")}
               for index in range(count)]
    return {"schema_version": 1, "kind": "skyfall_sr_window_execution",
            "plan": str(Path(plan_path).resolve()), "plan_sha256": _identity(plan),
            "window_views": window_views, "preserved_shards": sorted(complete),
            "windows": windows, "workers": workers}


def _load_execution(path):
    execution = sr._load_json(path)
    plan = sr._load_json(execution["plan"])
    if (execution.get("kind") != "skyfall_sr_window_execution"
            or execution.get("schema_version") != 1
            or execution.get("plan_sha256") != _identity(plan)):
        raise ValueError("Execution plan does not match the immutable logical plan")
    windows = execution["windows"]
    window_ids = [window["id"] for window in windows]
    selected = [view for window in windows for view in window["views"]]
    pending = [view for shard in plan["shards"] if shard["id"] not in execution["preserved_shards"]
               for view in shard["views"]]
    assignments = [window for worker in execution["workers"] for window in worker["windows"]]
    if (len(window_ids) != len(set(window_ids)) or selected != pending
            or len(assignments) != len(set(assignments)) or set(assignments) != set(window_ids)
            or any(not 1 <= len(window["views"]) <= 60 for window in windows)):
        raise ValueError("Execution windows/worker assignments do not cover pending views exactly once")
    return execution, plan


def _window_summary(plan, window, validator):
    directory = Path(window["output_dir"])
    manifest = directory / sr.MANIFEST_FILENAME
    summary_path = directory / sr.SUMMARY_FILENAME
    payload, targets = _validate_manifest(plan, manifest, window["views"], complete=True)
    validator.check(window, payload)
    summary = sr._load_json(summary_path)
    sr._check_summary(summary, shard=window, manifest_path=str(manifest), checkpoint=plan["checkpoint"],
                      zoom=float(plan["zoom"]), tiles=int(plan["expected_tiles_per_view"]),
                      parent_checkpoint=plan.get("parent_checkpoint"),
                      previous_supervision=plan.get("previous_supervision"),
                      planned_view_count=len(plan["view_ids"]))
    generated = summary.get("generated_sample_ids")
    reused = summary.get("reused_sample_ids")
    if not isinstance(generated, list) or not isinstance(reused, list):
        raise ValueError(f"Window summary does not identify exact generated/reused targets: {summary_path}")
    if not isinstance(summary.get("elapsed_sec"), (float, int)) or summary["elapsed_sec"] < 0:
        raise ValueError(f"Window lacks an actual invocation elapsed time: {summary_path}")
    return payload, targets, summary


def _window_command(plan, window):
    command = sr._shard_command(
        python=plan["python"], repo_root=plan["repo_root"], checkpoint=plan["checkpoint"],
        source_path=plan["source_path"], flowedit_manifests=plan["flowedit_manifests"],
        zoom=float(plan["zoom"]), output_dir=window["output_dir"], view_ids=window["views"],
        parent_checkpoint=plan.get("parent_checkpoint"),
        previous_supervision=plan.get("previous_supervision"), env=plan["env"],
        gs_backend=plan.get("gs_backend", "skyfall_native"))
    command += ["--resume", "--geometry_batch_views", str(len(window["views"]))]
    reuse = []
    for shard in plan["shards"]:
        path = Path(shard["output_dir"]) / sr.MANIFEST_FILENAME
        if set(shard["views"]) & set(window["views"]) and path.is_file():
            _validate_manifest(plan, path, shard["views"], complete=False)
            reuse.append(str(path))
    if reuse:
        command += ["--reuse_supervision", *reuse]
    return command


def run_worker(execution_path, worker_id):
    """Called once by idle_dispatch; every child inherits the same UUID lease."""
    execution, plan = _load_execution(execution_path)
    validator = _CompletedValidation(plan)
    workers = [worker for worker in execution["workers"] if worker["id"] == worker_id]
    if len(workers) != 1:
        raise ValueError(f"Unknown or duplicated stage worker: {worker_id}")
    worker = workers[0]
    windows = {window["id"]: window for window in execution["windows"]}
    result_path = Path(worker["result"])
    result = {"worker_id": worker_id, "execution_plan": str(execution_path),
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "status": "running", "windows": []}
    with _exclusive(str(result_path) + ".lock"):
        sr._write_json(result_path, result)
        try:
            for window_id in worker["windows"]:
                window = windows[window_id]
                summary_path = Path(window["output_dir"]) / sr.SUMMARY_FILENAME
                manifest_path = Path(window["output_dir"]) / sr.MANIFEST_FILENAME
                reused = False
                if summary_path.exists() and manifest_path.exists():
                    _window_summary(plan, window, validator)
                    reused = True
                else:
                    subprocess.run(_window_command(plan, window), check=True, cwd=plan["repo_root"])
                    _window_summary(plan, window, validator)
                result["windows"].append({"id": window_id, "reused_completed_window": reused,
                                           "summary": str(summary_path)})
                sr._write_json(result_path, result)
            result["status"] = "completed"
            sr._write_json(result_path, result)
        except BaseException as exc:
            result.update(status="failed", error=str(exc))
            sr._write_json(result_path, result)
            raise
    return result


def _publish(plan, execution, complete, validator):
    validated = {window["id"]: _window_summary(plan, window, validator) for window in execution["windows"]}
    windows = {window["id"]: window for window in execution["windows"]}
    for shard in plan["shards"]:
        if shard["id"] in complete:
            continue
        selected = [(windows[key], *value) for key, value in validated.items()
                    if set(windows[key]["views"]) & set(shard["views"])]
        if not selected:
            raise ValueError(f"No execution artifact for logical shard: {shard['id']}")
        targets = {}
        generated = set()
        reused = set()
        view_entries = {}
        reference = selected[0][1]
        for window, payload, samples, summary in selected:
            if payload["progressive"] != reference["progressive"]:
                raise ValueError("Window progressive identities conflict")
            for entry in payload["views"]:
                view_entries.setdefault(str(entry["id"]), []).append(entry)
            for sample_id, sample in samples.items():
                if sample["view_id"] in shard["views"]:
                    if sample_id in targets:
                        raise ValueError(f"Execution windows duplicate target {sample_id}")
                    targets[sample_id] = sample
            generated.update(summary["generated_sample_ids"])
            reused.update(summary["reused_sample_ids"])
        if set(targets) != _expected(plan, shard["views"]):
            raise ValueError(f"Execution windows do not cover logical shard {shard['id']}")
        manifest_path = Path(shard["output_dir"]) / sr.MANIFEST_FILENAME
        if manifest_path.exists():
            _, old_targets = _validate_manifest(plan, manifest_path, shard["views"], complete=False)
            old_targets.update({str(record["sample"]["sample_id"]): record["sample"]
                                for record in _journal(manifest_path)})
            for sample_id, sample in old_targets.items():
                if targets.get(sample_id) != sample:
                    raise ValueError(f"Window altered existing logical target {sample_id}")
        payload = copy.deepcopy(reference)
        payload["views"] = [sr._merge_view_entries(str(entry["id"]), view_entries[str(entry["id"])])
                            for entry in reference["views"]]
        for level in payload["levels"]:
            if float(level["zoom_factor"]) == float(plan["zoom"]):
                level["samples"] = [targets[sample_id] for view in shard["views"]
                                    for sample_id in sorted(targets) if targets[sample_id]["view_id"] == view]
        # Only contract/configuration metadata is projected. Invocation timings,
        # batches, model/scene loads and cache statistics belong to the window.
        metadata = {
            "schema_version", "kind", "stage", "start_checkpoint", "zoom_factors",
            "resolution", "max_views", "dloral_alignment", "geometry_neighbor_count",
            "views_collected", "curriculum_views", "flowedit_views",
            "real_replay_views", "include_real_replay", "views_skipped_by_max_views",
            "progressive", "parent_checkpoint", "previous_supervision",
            "carried_levels", "carried_samples",
        }
        summary = {key: value for key, value in selected[0][3].items() if key in metadata}
        generated &= set(targets)
        reused &= set(targets)
        summary.update(output_dir=shard["output_dir"], supervision_manifest=str(manifest_path),
                       target_view_ids=list(shard["views"]), views_selected=len(shard["views"]),
                       views_pending=len({targets[sample_id]["view_id"] for sample_id in generated}),
                       pending_tile_targets=len(generated), execution_scope="logical_projection",
                       views_skipped_by_target_selection=len(plan["view_ids"]) - len(shard["views"]),
                       samples_generated=len(generated), samples_reused=len(reused),
                       generated_sample_ids=sorted(generated), reused_sample_ids=sorted(reused),
                       elapsed_sec=None, execution_plan=str(Path(plan["output_dir"]) / EXECUTION_FILENAME),
                       execution_windows=[{"id": window["id"], "manifest": str(Path(window["output_dir"]) / sr.MANIFEST_FILENAME),
                                           "summary": str(Path(window["output_dir"]) / sr.SUMMARY_FILENAME),
                                           "timing_scope": "shared_window_invocation"}
                                          for window, _, _, _ in selected])
        sr._write_json(manifest_path, payload)
        sr._write_json(Path(shard["output_dir"]) / sr.SUMMARY_FILENAME, summary)


def execute_stage(plan_path, *, protocol, stage_dir, window_views=60):
    """Resume exact windows, dispatch long-lived lease holders, publish and strictly merge."""
    from scripts.idle_dispatch import MAX_LIVE_MONITORS, effective_gpu_indices, run_jobs
    plan_path = str(Path(plan_path).resolve())
    plan = sr._load_json(plan_path)
    if plan.get("kind") != sr.PLAN_KIND or plan.get("schema_version") != sr.SCHEMA_VERSION:
        raise ValueError("Not a versioned logical scene zoom shard plan")
    output = Path(plan["output_dir"])
    execution_path = output / EXECUTION_FILENAME
    with _exclusive(output / ".execution.lock"):
        _check_monitors(stage_dir)
        if protocol.get("output_dir"):
            _check_live_monitors(Path(protocol["output_dir"]) / "monitors" / f"sr{float(plan['zoom']):g}_generation")
        registry_path = output / "stage-attempts.json"
        attempts = sr._load_json(registry_path) if registry_path.exists() else []
        for previous_attempt in attempts:
            _check_live_monitors(previous_attempt["state_dir"])
        if execution_path.exists():
            previous_execution, _ = _load_execution(execution_path)
            for worker in previous_execution["workers"]:
                with _exclusive(str(worker["result"]) + ".lock"):
                    pass
        validator = _CompletedValidation(plan)
        complete = _complete_shards(plan, plan_path, validator)
        for shard in plan["shards"]:
            old_status = Path(stage_dir) / shard["id"] / "status.json"
            if (old_status.exists() and sr._load_json(old_status).get("phase") == "completed"
                    and shard["id"] not in complete):
                raise ValueError(f"Completed logical monitor has incomplete/conflicting artifacts: {old_status}")
        if len(complete) == len(plan["shards"]):
            return {"merge_report": sr.merge_shards(plan_path), "dispatch_records": []}
        if execution_path.exists():
            execution, _ = _load_execution(execution_path)
            if execution["window_views"] != window_views:
                raise ValueError("Existing execution window size changed; preserve its immutable execution plan")
        else:
            indices, _, _ = effective_gpu_indices(protocol, stage_dir)
            execution = _execution_plan(plan, plan_path, complete,
                                        min(len(indices), MAX_LIVE_MONITORS), window_views)
            sr._write_json(execution_path, execution)
        attempt_path = Path(stage_dir) / "window-attempt.json"
        attempt = {"execution_plan": str(execution_path), "plan_sha256": _identity(plan),
                   "state_dir": str(Path(stage_dir).resolve()),
                   "status": "running", "started_at": time.time()}
        sr._write_json(attempt_path, attempt)
        attempts.append(attempt)
        sr._write_json(registry_path, attempts)
        jobs = [{"id": worker["id"], "command": [plan["python"], "-u",
                  str(Path(plan["repo_root"]) / "scripts/prepare_scene_zoom_shards.py"),
                  "worker", "--execution-plan", str(execution_path), "--worker-id", worker["id"]],
                 "expected_outputs": [worker["result"]]}
                for worker in execution["workers"]]
        try:
            records = run_jobs(jobs, protocol=protocol, stage_dir=str(stage_dir))
            for worker in execution["workers"]:
                result = sr._load_json(worker["result"])
                if result.get("status") != "completed" or [item["id"] for item in result["windows"]] != worker["windows"]:
                    raise ValueError(f"Worker did not complete its exact assignments: {worker['id']}")
            _publish(plan, execution, complete, validator)
            report = sr.merge_shards(plan_path)
            attempt.update(status="completed", dispatch=records)
            return {"merge_report": report, "dispatch_records": records}
        except BaseException as exc:
            attempt.update(status="failed", error=str(exc))
            raise
        finally:
            attempt["ended_at"] = time.time()
            sr._write_json(attempt_path, attempt)
            sr._write_json(registry_path, attempts)

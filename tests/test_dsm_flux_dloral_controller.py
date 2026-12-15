from pathlib import Path
import copy
import math
import hashlib
import json
import sys
from types import SimpleNamespace

from PIL import Image
import pytest

from scripts import train_dsm_flux_dloral as controller


def resolve(tmp_path, **overrides):
    config = {key: str(tmp_path / key) for key in (
        "source_path", "output_dir", "dsm_prior", "flux_model_path", "vlm_model_path",
        "dloral_root", "dloral_sd_path", "dloral_ckpt", "dloral_spynet", "lock_dir",
    )}
    config.update(python=sys.executable, vlm_python=sys.executable, dloral_python=sys.executable)
    config.update(overrides)
    path = tmp_path / "config.json"
    controller.save(path, config)
    return controller.resolve_config(SimpleNamespace(config=path, source_path=None, output_dir=None,
                                                    base_checkpoint=None, gpu_indices=None))


@pytest.fixture
def completed_course(tmp_path):
    source = tmp_path / "old"
    protocol = resolve(tmp_path, output_dir=str(source), grid_size=1, cameras_per_target=1,
                       samples_per_pose=1, raster=4)
    base = Path(protocol["base_checkpoint"])
    base.parent.mkdir(parents=True)
    base.write_bytes(b"G0")
    protocol["base_sha256"] = controller.digest(base)
    controller.save(source / "protocol.json", protocol)
    state = {"status": "failed", "error": "controlled stop before SR", "completed": ["stage1_base"],
             "episodes": [], "sr2": {"checkpoint": "old-SR-must-not-be-used"}}

    def dispatch(stage, command):
        controller.save(source / "monitors" / stage / "dispatch.json",
                        {"jobs": [{"status": "completed", "command": command}]})

    dispatch("stage1_base", controller.base_command(protocol))
    checkpoint = base
    for index, (elevation, radius) in enumerate(zip(protocol["elevations"], protocol["radii"])):
        folder = controller.episode_directory(protocol, index)
        image = folder / "render_refine/00000.png"
        input_image = folder / "render/view_00000.png"
        for output in (image, input_image):
            output.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (4, 4), (index, 8, 16)).save(output)
        camera = {"image_width": 4, "image_height": 4, "fov_x": 1.0, "fov_y": 1.0,
                  "cx": 0.0, "cy": 0.0, "R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "T": [0, 0, 5]}
        sample_id = f"idu_e{index:02d}_v00000_s00"
        manifest = {"kind": "skyfall_flowedit_views", "teacher_backend": "flowedit",
                    "episode_idx": index, "checkpoint": str(checkpoint),
                    "checkpoint_sha256": controller.digest(checkpoint),
                    "sampler": protocol["sampler"], "teacher_model_path": protocol["flux_model_path"],
                    "elevation": elevation, "radius": radius, "views": [{
                        "id": sample_id, "camera": camera, "teacher_backend": "flowedit",
                        "source_stage": "stage2", "appearance_uid": 6, "sample_seed": 0,
                        "image_path": str(image), "image_sha256": controller.digest(image),
                        "input_image_path": str(input_image), "input_sha256": controller.digest(input_image),
                    }]}
        manifest_path = folder / "flowedit_views.json"
        controller.save(manifest_path, manifest)
        controller.save(folder / "flowedit_prepared.json", {
            "kind": "flowedit_stage2_prepared", "teacher_backend": "flowedit",
            "num_views": 1, "samples_per_view": 1,
            "views": [{"index": 0, "camera": camera, "render_path": str(input_image)}],
        })
        controller.save(folder / "flowedit_camera_course.json", {
            "teacher_backend": "flowedit", "episode_idx": index, "elevation": elevation,
            "radius": radius, "raster": 4, "fov_degrees": protocol["fov"],
            "cameras_per_target": 1, "samples_per_pose": 1, "num_views": 1, "num_images": 1,
            "sampler": protocol["sampler"], "flux_model_path": protocol["flux_model_path"],
            "checkpoint": str(checkpoint), "checkpoint_sha256": controller.digest(checkpoint),
            "grid": {"size": 1, "width": protocol["grid_width"], "height": protocol["grid_height"]},
        })
        iteration = 30000 + (index + 1) * 10000
        final = folder / "gs" / f"chkpnt{iteration}.pth"
        final.parent.mkdir()
        final.write_bytes(f"native GS {index}".encode())
        coverage = folder / "gs/native_teacher_coverage.json"
        controller.save(coverage, {
            "teacher_backend": "flowedit", "gs_backend": "skyfall_native", "coverage_complete": True,
            "target_count": 1, "visited_target_count": 1, "optimizer_updates": 9999,
            "start_iteration": iteration - 10000, "end_iteration": iteration,
            "checkpoint": str(final), "supervision_manifest": str(manifest_path),
            "targets": [{"sample_id": sample_id, "optimizer_updates": 7500}],
        })
        record = {"episode": index, "elevation": elevation, "radius": radius,
                  "input_checkpoint": str(checkpoint), "output_checkpoint": str(final),
                  "output_sha256": controller.digest(final), "teacher_manifest": str(manifest_path),
                  "teacher_backend": "flowedit", "unique_camera_poses": 1, "teacher_images": 1,
                  "loop_iterations": 10000, "optimizer_updates": 9999, "coverage": str(coverage)}
        state["episodes"].append(record)
        key = f"e{index:02d}_{elevation:02g}"
        state["completed"].extend(prefix + key for prefix in ("prepare_", "flowedit_", "native_"))
        dispatch("native_" + key, controller.native_command(protocol, index, checkpoint, manifest_path))
        checkpoint = final
    controller.save(source / "run_status.json", state)
    (source / "sr2").mkdir()
    (source / "sr2/old_prompts.json").write_text("old SR artifacts")
    return protocol


def reuse_config(tmp_path, source, **overrides):
    return resolve(tmp_path, output_dir=str(tmp_path / "new"), grid_size=1, cameras_per_target=1,
                   samples_per_pose=1, raster=4, max_zoom=2, curriculum_source=source["output_dir"],
                   **overrides)


@pytest.mark.parametrize("zoom", [0, 1, 3, 8, True, 2.0, "2", None])
def test_rejects_invalid_max_zoom(tmp_path, zoom):
    with pytest.raises(ValueError, match="max_zoom"):
        resolve(tmp_path, max_zoom=zoom)


@pytest.mark.parametrize("zoom,end", [(2, 90800), (4, 134000)])
def test_plan_ends_at_selected_zoom(tmp_path, zoom, end):
    protocol = resolve(tmp_path, max_zoom=zoom)
    stages = controller.training_plan(protocol)
    assert [stage["stage"] for stage in stages] == ["g0", *[f"curriculum_{i}" for i in range(5)],
                                                           "sr2", *(["sr4"] if zoom == 4 else []),
                                                           "final_evaluation"]
    assert stages[-1]["input_checkpoint"].endswith(f"sr{zoom}_train/chkpnt{end}.pth")
    assert stages[-1]["command"][stages[-1]["command"].index("--iteration") + 1] == str(end)


def test_reuse_plan_is_read_only_and_has_no_upstream_commands(tmp_path, completed_course):
    source = Path(completed_course["output_dir"])
    before = {str(path): path.read_bytes() for path in source.rglob("*") if path.is_file()}
    protocol = reuse_config(tmp_path, completed_course)
    stages = controller.training_plan(protocol)
    assert stages[0]["action"] == "reuse" and stages[0]["command"] is None
    for stage in stages[1:6]:
        assert stage["action"] == "reuse" and stage["source"] == str(source)
        assert not any("command" in key for key in stage)
    assert stages[6]["input_native_checkpoint"].endswith("e04_45/gs/chkpnt80000.pth")
    assert stages[6]["prepare_command"].count("--flowedit-manifests") == 1
    assert stages[-1]["input_checkpoint"].endswith("sr2_train/chkpnt90800.pth")
    assert before == {str(path): path.read_bytes() for path in source.rglob("*") if path.is_file()}
    assert not Path(protocol["output_dir"]).exists()


@pytest.mark.parametrize("field,value", [
    ("source_path", "/different/dataset"), ("dsm_prior", "/different/dsm"),
    ("flux_model_path", "/different/flux"), ("idu_steps_per_episode", 10001),
    ("radii", [300, 275, 275, 250, 249]), ("fov", 61),
    ("sampler", {"n_max": 9}),
])
def test_rejects_incompatible_source(tmp_path, completed_course, field, value):
    with pytest.raises(ValueError, match=field):
        reuse_config(tmp_path, completed_course, **{field: value})


@pytest.mark.parametrize("pollution", ["checkpoint", "teacher", "backend", "coverage", "episode", "recipe"])
def test_rejects_incomplete_or_polluted_source(tmp_path, completed_course, pollution):
    source = Path(completed_course["output_dir"])
    episode = source / "curriculum/e04_45"
    if pollution == "checkpoint":
        (episode / "gs/chkpnt80000.pth").write_bytes(b"changed")
    elif pollution == "teacher":
        Image.new("RGB", (4, 4), (255, 0, 0)).save(episode / "render_refine/00000.png")
    else:
        path = {"backend": episode / "flowedit_views.json",
                "coverage": episode / "gs/native_teacher_coverage.json",
                "episode": source / "run_status.json",
                "recipe": source / "monitors/native_e04_45/dispatch.json"}[pollution]
        data = controller.load(path)
        if pollution == "backend":
            data["teacher_backend"] = "klein"
        elif pollution == "coverage":
            data["targets"][0]["optimizer_updates"] = 0
        elif pollution == "episode":
            data["episodes"].pop()
        else:
            argv = data["jobs"][0]["command"]
            argv[argv.index("--native_density_mode") + 1] = "abs"
        controller.save(path, data)
    with pytest.raises(ValueError, match="curriculum_source"):
        reuse_config(tmp_path, completed_course)


@pytest.mark.parametrize("relative", ["", "child"])
def test_rejects_overlapping_reuse_destination(tmp_path, completed_course, relative):
    source = Path(completed_course["output_dir"])
    with pytest.raises(ValueError, match="disjoint"):
        resolve(tmp_path, curriculum_source=str(source), output_dir=str(source / relative))


def install_fake_sr(monkeypatch, protocol, *, leave_unvisited=False, geometry_receipts=False):
    from scripts import idle_dispatch

    calls = []
    root = Path(protocol["output_dir"])
    sample_ids = [f"zoom2_target_{index}" for index in range(protocol["sr_teacher_counts"]["2"])]
    stages = controller.training_plan(protocol)
    sr_stage = next(stage for stage in stages if stage["stage"] == "sr2")
    final_stage = stages[-1]
    start_iteration = protocol["base_iterations"] + (0 if protocol["sr_only"] else
        len(protocol["elevations"]) * protocol["idu_steps_per_episode"])
    end_iteration = start_iteration + protocol["sr"]["2"]["steps"]

    def generation(plan, **kwargs):
        calls.append(("generation", str(plan)))
        assert Path(plan) == root / "sr2/plan.json"
        controller.save(root / "sr2/supervision.json", {
            "levels": [{"zoom_factor": 2, "samples": [{"sample_id": name} for name in sample_ids]}],
        })
        return {"dispatch_records": [], "merge_report": {"complete": True}}

    def cpu(command, **kwargs):
        calls.append(("prepare", command))
        assert "--zoom" in command and command[command.index("--zoom") + 1] == "2"
        assert "--previous-supervision" not in command

    def run_jobs(jobs, **kwargs):
        for job in jobs:
            argv = job["command"]
            script = Path(argv[2]).name
            calls.append((script, argv))
            if script == "train.py":
                assert argv[argv.index("--start_checkpoint") + 1] == sr_stage["input_native_checkpoint"]
                assert argv[argv.index("--idu_sr_zoom") + 1] == "2"
                final = root / f"sr2_train/chkpnt{end_iteration}.pth"
                final.parent.mkdir(parents=True, exist_ok=True)
                final.write_bytes(b"fitted 2x native GS")
                targets = [{"sample_id": name, "optimizer_updates": 1} for name in sample_ids]
                if leave_unvisited:
                    targets[-1]["optimizer_updates"] = 0
                controller.save(root / "sr2_train/native_sr_coverage.json", {
                    "zoom_factor": 2, "coverage_complete": True, "target_count": len(sample_ids),
                    "visited_target_count": len(sample_ids), "optimizer_updates": protocol["sr"]["2"]["steps"] - 1,
                    "start_iteration": start_iteration, "end_iteration": end_iteration, "checkpoint": str(final),
                    "targets": targets,
                })
                if geometry_receipts:
                    write_geometry_receipt(protocol, final, stage2=True, start_iteration=start_iteration)
            elif script == "evaluate_stage1.py":
                assert argv[argv.index("--iteration") + 1] == str(end_iteration)
                controller.save(Path(final_stage["evaluation_report"]), {"iteration": end_iteration, "rgb": {"psnr": 20}})
            else:
                pytest.fail(f"Unexpected upstream work: {argv}")
        return []

    monkeypatch.setattr(controller, "check_assets", lambda _: None)
    monkeypatch.setattr(controller.subprocess, "run", cpu)
    monkeypatch.setattr(idle_dispatch, "run_jobs", run_jobs)
    monkeypatch.setitem(sys.modules, "scripts.scene_zoom_stage", SimpleNamespace(execute_stage=generation))
    return calls, sample_ids


def test_reused_execution_completes_only_2x_and_preserves_source(tmp_path, completed_course, monkeypatch):
    protocol = reuse_config(tmp_path, completed_course)
    source = Path(completed_course["output_dir"])
    before = {str(path): path.read_bytes() for path in source.rglob("*") if path.is_file()}
    calls, sample_ids = install_fake_sr(monkeypatch, protocol)
    controller.execute(protocol)
    root = Path(protocol["output_dir"])
    state = controller.load(root / "run_status.json")
    assert state["status"] == "training_complete"
    assert state["final_native_checkpoint"] == str(root / "sr2_train/chkpnt90800.pth")
    assert state["sr2"]["sha256"] == controller.digest(Path(state["final_native_checkpoint"]))
    assert {item["sample_id"] for item in state["sr2"]["summary"]["targets"]} == set(sample_ids)
    assert all(item["optimizer_updates"] > 0 for item in state["sr2"]["summary"]["targets"])
    assert len(state["episodes"]) == 5 and state["curriculum_reused"]
    assert state["completed"] == ["sr2_generation", "sr2_training", "final_evaluation"]
    assert [name for name, _ in calls] == ["prepare", "generation", "train.py", "evaluate_stage1.py"]
    assert not any((root / name).exists() for name in ("curriculum", "sr4", "sr4_train", "sr2/old_prompts.json"))
    assert before == {str(path): path.read_bytes() for path in source.rglob("*") if path.is_file()}
    changed = reuse_config(tmp_path, completed_course, sr={"2": {"steps": 10801}})
    with pytest.raises(ValueError, match="configuration changed"):
        controller.execute(changed)


def test_reused_execution_refuses_zero_update_sr_target(tmp_path, completed_course, monkeypatch):
    protocol = reuse_config(tmp_path, completed_course)
    calls, _ = install_fake_sr(monkeypatch, protocol, leave_unvisited=True)
    with pytest.raises(ValueError, match="incomplete target/update coverage"):
        controller.execute(protocol)
    state = controller.load(Path(protocol["output_dir"]) / "run_status.json")
    assert state["status"] == "failed" and "final_native_checkpoint" not in state
    assert not any(name == "evaluate_stage1.py" for name, _ in calls)


def test_source_revalidated_before_dispatch(tmp_path, completed_course, monkeypatch):
    protocol = reuse_config(tmp_path, completed_course)
    calls, _ = install_fake_sr(monkeypatch, protocol)
    Path(protocol["curriculum_reuse"]["final_checkpoint"]).write_bytes(b"changed after plan")
    with pytest.raises(ValueError, match="curriculum_source"):
        controller.execute(protocol)
    assert calls == []


def test_reused_execution_refuses_duplicate_sr_target_ids(tmp_path, completed_course, monkeypatch):
    protocol = reuse_config(tmp_path, completed_course)
    calls, _ = install_fake_sr(monkeypatch, protocol)
    save = controller.save

    def duplicate_target(path, payload):
        if Path(path).name == "supervision.json":
            samples = payload["levels"][0]["samples"]
            samples[-1]["sample_id"] = samples[0]["sample_id"]
        save(path, payload)

    monkeypatch.setattr(controller, "save", duplicate_target)
    with pytest.raises(ValueError, match="incomplete target/update coverage"):
        controller.execute(protocol)
    assert not any(name == "evaluate_stage1.py" for name, _ in calls)


def test_reuse_rejects_conflicting_g0(tmp_path, completed_course):
    with pytest.raises(ValueError, match="base_checkpoint conflicts"):
        reuse_config(tmp_path, completed_course, base_checkpoint=str(tmp_path / "different_G0.pth"))


def continuation_config(tmp_path, **overrides):
    settings = {
        "base_checkpoint": str(tmp_path / "initial/chkpnt90800.pth"),
        "base_iterations": 90800, "curriculum_only": True, "curriculum_episode_offset": 5,
        "max_zoom": 2, "elevations": [35, 25, 17.71809967124576], "radii": [250, 250, 250],
    }
    settings.update(overrides)
    return resolve(tmp_path, **settings)


@pytest.mark.parametrize("value", [0, 1, "true", None, [], {}])
def test_rejects_nonboolean_curriculum_only(tmp_path, value):
    with pytest.raises(ValueError, match="curriculum_only must be a boolean"):
        resolve(tmp_path, curriculum_only=value)


@pytest.mark.parametrize("value", [-1, True, 5.0, "5", None])
def test_rejects_invalid_curriculum_offset(tmp_path, value):
    with pytest.raises(ValueError, match="curriculum_episode_offset must be a nonnegative integer"):
        continuation_config(tmp_path, curriculum_episode_offset=value)


def test_continuation_requires_explicit_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="requires an explicit base_checkpoint"):
        continuation_config(tmp_path, base_checkpoint=None)


def test_continuation_rejects_complete_source_reuse_before_reading_source(tmp_path):
    with pytest.raises(ValueError, match="curriculum_source only supports.*offset=0"):
        continuation_config(tmp_path, curriculum_source=str(tmp_path / "nonexistent"))


def test_continuation_plan_ends_at_native_120800_without_sr(tmp_path):
    protocol = continuation_config(tmp_path)
    stages = controller.training_plan(protocol)
    assert controller.zoom_levels(protocol) == ()
    assert protocol["sr_teacher_counts"] == {}
    assert protocol["curriculum_image_count"] == 324
    assert [stage["stage"] for stage in stages] == [
        "g0", "curriculum_5", "curriculum_6", "curriculum_7", "final_evaluation",
    ]
    assert stages[0]["action"] == "reuse" and stages[0]["command"] is None
    assert stages[0]["checkpoint_iteration"] == 90800
    assert stages[0]["loop_iterations"] == stages[0]["optimizer_updates"] == 0
    checkpoint = protocol["base_checkpoint"]
    for index, (stage, name) in enumerate(zip(stages[1:-1], ("e05_35", "e06_25", "e07_17.7181"))):
        folder = Path(protocol["output_dir"]) / "curriculum" / name
        assert controller.episode_directory(protocol, index) == folder
        assert stage["episode"] == index + 5
        assert stage["input_checkpoint"] == checkpoint
        for command, flag in ((stage["prepare_command"], "--checkpoint"),
                              (stage["train_command"], "--start_checkpoint")):
            assert command[command.index(flag) + 1] == checkpoint
        assert stage["prepare_command"][stage["prepare_command"].index("--episode-index") + 1] == str(index + 5)
        assert stage["train_command"][stage["train_command"].index("--idu_supervision_manifest") + 1] == str(folder / "flowedit_views.json")
        assert stage["teacher_images"] == 108
        assert len(stage["generation_commands"]) == 6
        assert stage["loop_iterations"] == 10000 and stage["optimizer_updates"] == 9999
        checkpoint = str(folder / "gs" / f"chkpnt{90800 + (index + 1) * 10000}.pth")
    assert stages[-1]["input_checkpoint"] == checkpoint
    assert stages[-1]["command"][stages[-1]["command"].index("--iteration") + 1] == "120800"
    assert stages[-1]["evaluation_report"] == str(Path(checkpoint).parent / "stage1_eval_120800.json")
    commands = [stage["train_command"] for stage in stages[1:-1]]
    commands += [job["command"] for stage in stages[1:-1] for job in stage["generation_commands"]]
    commands += [stage["prepare_command"] for stage in stages[1:-1]]
    commands.append(stages[-1]["command"])
    assert not any(any(token in " ".join(command).lower() for token in (
        "dloral", "vlm", "prepare_scene_zoom_shards", "--idu_sr_zoom",
    )) for command in commands)


def install_curriculum_assets(monkeypatch, tmp_path, protocol):
    checkout = tmp_path / "dependencies"
    for key in ("source_path", "flux_model_path"):
        Path(protocol[key]).mkdir(parents=True, exist_ok=True)
    Path(protocol["dsm_prior"]).write_bytes(b"prior")
    (Path(protocol["source_path"]) / "points3D.ply").write_bytes(b"cached points")
    for relative in ("submodules/FlowEdit/idu_refine.py", "submodules/MoGe/idu_depth.py",
                     "scripts/run_widefe_shard.py", "scripts/wait_for_idle_gpu.py"):
        dependency = checkout / relative
        dependency.parent.mkdir(parents=True, exist_ok=True)
        dependency.touch()
    monkeypatch.setattr(controller, "REPO_ROOT", checkout)




@pytest.mark.parametrize("iteration", [80000, 90801, True, "90800"])
def test_continuation_rejects_actual_checkpoint_iteration_before_dispatch(tmp_path, monkeypatch, iteration):
    import torch
    from scripts import idle_dispatch

    protocol = continuation_config(tmp_path)
    checkpoint = Path(protocol["base_checkpoint"])
    checkpoint.parent.mkdir()
    torch.save(({"tensor": torch.zeros(1)}, iteration), checkpoint)
    install_curriculum_assets(monkeypatch, tmp_path, protocol)
    monkeypatch.setattr(idle_dispatch, "run_jobs", lambda *args, **kwargs: pytest.fail("Dispatched invalid checkpoint"))
    with pytest.raises(ValueError, match="base_checkpoint iteration.*does not match base_iterations=90800"):
        controller.execute(protocol)
    assert not (Path(protocol["output_dir"]) / "run_status.json").exists()




@pytest.mark.parametrize("geometry_enabled,missing_geometry", [(False, False), (True, False), (True, True)])
def test_continuation_execution_records_offset_manifest_and_producer_chain(
        tmp_path, monkeypatch, geometry_enabled, missing_geometry):
    from scripts import idle_dispatch, prepare_widefe

    protocol = continuation_config(tmp_path, grid_size=1, cameras_per_target=1,
                                   samples_per_pose=1, raster=4,
                                   dsm_geometry={"enabled": geometry_enabled})
    initial = Path(protocol["base_checkpoint"])
    initial.parent.mkdir()
    initial.write_bytes(b"original 2x native GS")
    if geometry_enabled:
        Path(protocol["dsm_prior"]).write_bytes(b"registered DSM")
        write_geometry_receipt(protocol, initial, stage2=True, start_iteration=80000)
    root = Path(protocol["output_dir"])
    calls = []

    def option(argv, flag):
        return argv[argv.index(flag) + 1]

    def run_jobs(jobs, **kwargs):
        for job in jobs:
            argv = job["command"]
            script = Path(argv[2]).name
            calls.append(script)
            if script == "prepare_widefe.py":
                current = controller.load(root / "protocol.json")
                episode = int(option(argv, "--episode-index"))
                elevation, radius = float(option(argv, "--elevation")), float(option(argv, "--radius"))
                assert prepare_widefe._resolve_course(current, elevation, radius, episode) == episode
                producer, source, _ = prepare_widefe._resolve_checkpoint(current, option(argv, "--checkpoint"), episode)
                assert source == ("verified_stage1" if episode == 5 else "previous_completed_idu")
                folder = Path(option(argv, "--output-dir"))
                rendered = folder / "render/view_00000.png"
                rendered.parent.mkdir(parents=True)
                Image.new("RGB", (4, 4), (episode, 8, 16)).save(rendered)
                controller.save(folder / "flowedit_prepared.json", {
                    "kind": "flowedit_stage2_prepared", "teacher_backend": "flowedit",
                    "episode_dir": str(folder), "checkpoint": str(producer),
                    "num_views": 1, "samples_per_view": 1,
                    "views": [{"index": 0, "camera": {}, "render_path": str(rendered)}],
                })
            elif script == "run_widefe_shard.py":
                folder = Path(option(argv, "--prepared")).parent
                output = folder / "render_refine/00000.png"
                output.parent.mkdir()
                Image.new("RGB", (4, 4), (1, 2, 3)).save(output)
            elif script == "train.py":
                assert "--idu_sr_zoom" not in argv
                manifest_path = Path(option(argv, "--idu_supervision_manifest"))
                manifest = controller.load(manifest_path)
                episode = manifest["episode_idx"]
                assert manifest["views"][0]["id"] == f"idu_e{episode:02d}_v00000_s00"
                producer = Path(option(argv, "--start_checkpoint"))
                assert manifest["checkpoint"] == str(producer)
                assert manifest["checkpoint_sha256"] == controller.digest(producer)
                assert producer == (initial if episode == 5 else Path(controller.load(root / "run_status.json")["episodes"][-1]["output_checkpoint"]))
                iteration = 90800 + (episode - 4) * 10000
                folder = Path(option(argv, "-m"))
                folder.mkdir()
                final = folder / f"chkpnt{iteration}.pth"
                final.write_bytes(f"native course {episode}".encode())
                controller.save(folder / "native_teacher_coverage.json", {
                    "coverage_complete": True, "target_count": 1, "visited_target_count": 1,
                    "optimizer_updates": 9999, "start_iteration": iteration - 10000,
                    "end_iteration": iteration,
                    "targets": [{"sample_id": manifest["views"][0]["id"], "optimizer_updates": 1}],
                })
                if geometry_enabled and not missing_geometry:
                    write_geometry_receipt(protocol, final, stage2=True, start_iteration=iteration - 10000)
            elif script == "evaluate_stage1.py":
                assert option(argv, "--iteration") == "120800"
                assert Path(option(argv, "--model")) == root / "curriculum/e07_17.7181/gs"
                controller.save(root / "curriculum/e07_17.7181/gs/stage1_eval_120800.json",
                                {"iteration": 120800, "rgb": {"psnr": 20}})
            else:
                pytest.fail(f"Unexpected SR/VLM or other command: {argv}")
        return []

    monkeypatch.setattr(controller, "check_assets", lambda _: None)
    monkeypatch.setattr(idle_dispatch, "run_jobs", run_jobs)
    monkeypatch.setattr(controller.subprocess, "run", lambda *args, **kwargs: pytest.fail("Unexpected SR CPU command"))
    if missing_geometry:
        with pytest.raises(FileNotFoundError, match="dsm_geometry_summary"):
            controller.execute(protocol)
        state = controller.load(root / "run_status.json")
        assert state["status"] == "failed"
        assert "native_e05_35" not in state["completed"]
        assert not state["episodes"]
        return
    controller.execute(protocol)
    state = controller.load(root / "run_status.json")
    assert state["status"] == "training_complete"
    assert [record["episode"] for record in state["episodes"]] == [5, 6, 7]
    assert sum(record["optimizer_updates"] for record in state["episodes"]) == 29997
    assert state["final_native_checkpoint"] == str(root / "curriculum/e07_17.7181/gs/chkpnt120800.pth")
    assert state["final_evaluation"] == str(root / "curriculum/e07_17.7181/gs/stage1_eval_120800.json")
    assert state["completed"] == [
        *(prefix + name for name in ("e05_35", "e06_25", "e07_17.7181")
          for prefix in ("prepare_", "flowedit_", "native_")),
        "final_evaluation",
    ]
    assert calls == ["prepare_widefe.py", "run_widefe_shard.py", "train.py"] * 3 + ["evaluate_stage1.py"]
    assert not any(key.startswith("sr") for key in state)
    assert not any((root / name).exists() for name in ("stage1_dsm", "sr2", "sr2_train", "sr4", "sr4_train"))
    assert initial.read_bytes() == b"original 2x native GS"
    if geometry_enabled:
        assert all(record["dsm_geometry"]["summary"]["supported_optimizer_steps"]["depth"] > 0
                   for record in state["episodes"])
        assert all(record["dsm_geometry"] == state["dsm_geometry"][f"native_e{record['episode']:02d}_{record['elevation']:02g}"]
                   for record in state["episodes"])


def test_complete_curriculum_reuse_can_stop_before_sr(tmp_path, completed_course):
    protocol = reuse_config(tmp_path, completed_course, curriculum_only=True)
    stages = controller.training_plan(protocol)
    assert controller.zoom_levels(protocol) == ()
    assert len(stages) == 7
    assert all(stage["action"] == "reuse" for stage in stages[:-1])
    assert stages[-1]["input_checkpoint"].endswith("e04_45/gs/chkpnt80000.pth")
    assert stages[-1]["command"][stages[-1]["command"].index("--iteration") + 1] == "80000"


@pytest.mark.parametrize("payload", [{}, ({"model": "data"},), ({"model": "data"}, 90800, "extra")])
def test_initial_checkpoint_rejects_invalid_payload(tmp_path, payload):
    import torch

    protocol = continuation_config(tmp_path)
    checkpoint = Path(protocol["base_checkpoint"])
    checkpoint.parent.mkdir()
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="base_checkpoint must contain"):
        controller.validate_initial_checkpoint(protocol)


def write_sr_camera_sources(tmp_path, elevations, radii, *, poses=1, samples=1, episodes=None):
    """Camera-only source artifacts deliberately have no producer run/status receipts."""
    source = tmp_path / "camera_sources"
    source.mkdir()
    checkpoint = source / "old_camera_producer.pth"
    checkpoint.write_bytes(b"older native checkpoint, not the SR parent")
    image = source / "old_teacher.png"
    Image.new("RGB", (4, 4), (1, 2, 3)).save(image)
    paths = []
    for episode, elevation, radius in zip(episodes or range(len(elevations)), elevations, radii):
        views = []
        for pose in range(poses):
            camera = {"image_width": 4, "image_height": 4,
                      "fov_x": math.radians(60), "fov_y": math.radians(60), "cx": 0, "cy": 0,
                      "R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "T": [pose, episode, 5]}
            for sample in range(samples):
                views.append({"id": f"idu_e{episode:02d}_v{pose:05d}_s{sample:02d}",
                              "camera": copy.deepcopy(camera), "teacher_backend": "flowedit",
                              "source_stage": "stage2", "appearance_uid": 6,
                              "sample_seed": sample, "image_path": str(image)})
        path = source / f"e{episode:02d}.json"
        controller.save(path, {"schema_version": 1, "kind": "skyfall_flowedit_views",
                               "teacher_backend": "flowedit", "checkpoint": str(checkpoint),
                               "episode_idx": episode, "elevation": elevation, "radius": radius,
                               "views": views})
        paths.append(str(path))
    return paths


@pytest.fixture
def sr_sources(tmp_path):
    return write_sr_camera_sources(tmp_path, [85, 17.71809967124576], [300, 250], episodes=[0, 7])


def sr_only_config(tmp_path, paths, **overrides):
    settings = {
        "sr_only": True, "base_checkpoint": str(tmp_path / "initial/chkpnt120800.pth"),
        "base_iterations": 120800, "max_zoom": 2, "sr_camera_manifests": paths,
        "elevations": [85, 17.71809967124576], "radii": [300, 250],
        "grid_size": 1, "cameras_per_target": 1, "samples_per_pose": 1, "raster": 4,
        "sr": {"2": {"steps": 64}}, "flux_model_path": None,
    }
    settings.update(overrides)
    return resolve(tmp_path, **settings)


@pytest.mark.parametrize("value", [0, 1, "true", None, [], {}])
def test_rejects_nonboolean_sr_only(tmp_path, value):
    with pytest.raises(ValueError, match="sr_only must be a boolean"):
        resolve(tmp_path, sr_only=value)


@pytest.mark.parametrize("overrides,message", [
    ({"curriculum_only": True}, "mutually exclusive"),
    ({"curriculum_source": "/nonexistent"}, "mutually exclusive"),
    ({"curriculum_episode_offset": 1}, "offset=0"),
    ({"base_checkpoint": None}, "explicit base_checkpoint and base_iterations"),
    ({"sr_camera_manifests": []}, "requires sr_camera_manifests"),
    ({"sr_camera_manifests": "not-a-list"}, "list of nonempty paths"),
    ({"sr_only": False}, "only valid in sr_only"),
])
def test_sr_only_rejects_conflicting_or_missing_options(tmp_path, sr_sources, overrides, message):
    with pytest.raises(ValueError, match=message):
        sr_only_config(tmp_path, sr_sources, **overrides)


def test_sr_only_requires_explicit_iteration_instead_of_default(tmp_path, sr_sources):
    with pytest.raises(ValueError, match="explicit base_checkpoint and base_iterations"):
        resolve(tmp_path, sr_only=True, base_checkpoint="/initial.pth", sr_camera_manifests=sr_sources)


@pytest.mark.parametrize("selection", ["missing", "duplicate", "reversed"])
def test_sr_only_rejects_missing_duplicate_or_misordered_camera_sources(tmp_path, sr_sources, selection):
    paths = {"missing": sr_sources[:1], "duplicate": sr_sources[:1] * 2,
             "reversed": sr_sources[::-1]}[selection]
    with pytest.raises(ValueError, match="sr_camera_manifests"):
        sr_only_config(tmp_path, paths)


@pytest.mark.parametrize("field,value", [
    ("schema_version", 2), ("kind", "other"), ("teacher_backend", "klein"),
    ("elevation", 84), ("radius", 275), ("views", []),
])
def test_sr_only_rejects_incompatible_camera_manifest(tmp_path, sr_sources, field, value):
    path = Path(sr_sources[0])
    manifest = controller.load(path)
    manifest[field] = value
    controller.save(path, manifest)
    with pytest.raises(ValueError):
        sr_only_config(tmp_path, sr_sources)


@pytest.mark.parametrize("field,value", [
    ("camera", {}), ("id", "not-a-native-camera"), ("source_stage", "real_replay"),
    ("appearance_uid", 5), ("sample_seed", 1),
])
def test_sr_only_rejects_incompatible_camera_record(tmp_path, sr_sources, field, value):
    path = Path(sr_sources[0])
    manifest = controller.load(path)
    manifest["views"][0][field] = value
    controller.save(path, manifest)
    with pytest.raises(ValueError):
        sr_only_config(tmp_path, sr_sources)


@pytest.mark.parametrize("overrides", [
    {"grid_size": 2}, {"cameras_per_target": 2}, {"samples_per_pose": 2},
    {"raster": 8}, {"fov": 45},
])
def test_sr_only_rejects_camera_configuration_mismatch(tmp_path, sr_sources, overrides):
    with pytest.raises(ValueError, match="sr_camera_manifests"):
        sr_only_config(tmp_path, sr_sources, **overrides)


def test_sr_only_rejects_missing_camera_source(tmp_path, sr_sources):
    Path(sr_sources[0]).unlink()
    with pytest.raises(FileNotFoundError, match="manifest"):
        sr_only_config(tmp_path, sr_sources)


def test_sr_only_formal_plan_has_all_eight_sources_and_no_course_training(tmp_path):
    elevations = [85, 75, 65, 55, 45, 35, 25, 17.71809967124576]
    radii = [300, 275, 275, 250, 250, 250, 250, 250]
    paths = write_sr_camera_sources(tmp_path, elevations, radii, poses=54, samples=2)
    protocol = sr_only_config(tmp_path, paths, elevations=elevations, radii=radii,
                              grid_size=3, cameras_per_target=6, samples_per_pose=2,
                              sr={"2": {"steps": 17280}})
    stages = controller.training_plan(protocol)
    assert [stage["stage"] for stage in stages] == ["g0", "sr2", "final_evaluation"]
    assert stages[0]["action"] == "reuse" and stages[0]["command"] is None
    assert stages[0]["checkpoint_iteration"] == 120800
    assert protocol["curriculum_image_count"] == 0
    assert protocol["sr_view_count"] == 864 and protocol["sr_teacher_counts"] == {"2": 3456}
    assert stages[1]["input_native_checkpoint"] == protocol["base_checkpoint"]
    assert stages[1]["loop_iterations"] == 17280 and stages[1]["optimizer_updates"] == 17279
    command = stages[1]["prepare_command"]
    begin = command.index("--flowedit-manifests") + 1
    assert command[begin:command.index("--views-per-shard")] == paths
    assert stages[-1]["input_checkpoint"].endswith("sr2_train/chkpnt138080.pth")
    assert stages[-1]["command"][stages[-1]["command"].index("--iteration") + 1] == "138080"
    assert not Path(protocol["output_dir"]).exists()


def test_sr_only_optional_fourfold_stage_continues_from_fitted_twofold(tmp_path, sr_sources):
    protocol = sr_only_config(tmp_path, sr_sources, max_zoom=4)
    stages = controller.training_plan(protocol)
    assert [stage["stage"] for stage in stages] == ["g0", "sr2", "sr4", "final_evaluation"]
    assert stages[2]["input_native_checkpoint"].endswith("sr2_train/chkpnt120864.pth")
    command = stages[2]["prepare_command"]
    assert command[command.index("--previous-supervision") + 1].endswith("sr2/supervision.json")
    assert stages[-1]["input_checkpoint"].endswith("sr4_train/chkpnt164064.pth")


def test_sr_only_execution_and_resume_keep_camera_receipt_not_fake_courses(tmp_path, sr_sources, monkeypatch):
    protocol = sr_only_config(tmp_path, sr_sources)
    checkpoint = Path(protocol["base_checkpoint"])
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"completed native low-angle GS at 120800")
    before = {path: Path(path).read_bytes() for path in sr_sources}
    calls, _ = install_fake_sr(monkeypatch, protocol)
    controller.execute(protocol)
    controller.execute(protocol)
    root = Path(protocol["output_dir"])
    state = controller.load(root / "run_status.json")
    assert state["status"] == "training_complete" and state["episodes"] == []
    assert state["camera_sources"] == protocol["sr_camera_manifest_identities"]
    assert controller.load(root / "protocol.json")["sr_camera_manifests"] == sr_sources
    assert state["completed"] == ["sr2_generation", "sr2_training", "final_evaluation"]
    assert state["final_native_checkpoint"] == str(root / "sr2_train/chkpnt120864.pth")
    assert state["sr2"]["summary"]["start_iteration"] == 120800
    assert state["sr2"]["summary"]["end_iteration"] == 120864
    assert state["sr2"]["summary"]["optimizer_updates"] == 63
    assert [name for name, _ in calls] == ["prepare", "generation", "train.py", "evaluate_stage1.py"] * 2
    assert not any((root / name).exists() for name in ("curriculum", "stage1_dsm", "sr4", "sr4_train"))
    assert before == {path: Path(path).read_bytes() for path in sr_sources}
    assert checkpoint.read_bytes() == b"completed native low-angle GS at 120800"


@pytest.mark.parametrize("resolve_again", [False, True])
def test_sr_only_refuses_mutated_manifest_before_dispatch_or_resume(tmp_path, sr_sources, monkeypatch, resolve_again):
    protocol = sr_only_config(tmp_path, sr_sources)
    checkpoint = Path(protocol["base_checkpoint"])
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"native low-angle GS")
    calls, _ = install_fake_sr(monkeypatch, protocol)
    controller.execute(protocol)
    calls.clear()
    path = Path(sr_sources[0])
    manifest = controller.load(path)
    manifest["provenance_note"] = "different camera manifest identity"
    controller.save(path, manifest)
    if resolve_again:
        protocol = sr_only_config(tmp_path, sr_sources)
    with pytest.raises(ValueError, match="configuration changed|sr_camera_manifests changed"):
        controller.execute(protocol)
    assert calls == []


@pytest.mark.parametrize("pollution", ["identity", "missing_receipt", "invented_course"])
def test_sr_only_refuses_mutated_camera_receipt_on_resume(tmp_path, sr_sources, monkeypatch, pollution):
    protocol = sr_only_config(tmp_path, sr_sources)
    checkpoint = Path(protocol["base_checkpoint"])
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"native low-angle GS")
    calls, _ = install_fake_sr(monkeypatch, protocol)
    controller.execute(protocol)
    calls.clear()
    path = Path(protocol["output_dir"]) / "run_status.json"
    state = controller.load(path)
    if pollution == "identity":
        state["camera_sources"][0]["sha256"] = "0" * 64
    elif pollution == "missing_receipt":
        del state["camera_sources"]
    else:
        state["episodes"].append({"episode": 0, "action": "reuse"})
    controller.save(path, state)
    with pytest.raises(ValueError, match="camera sources or curriculum state changed"):
        controller.execute(protocol)
    assert calls == []


def test_sr_only_rejects_duplicate_view_ids(tmp_path, sr_sources):
    path = Path(sr_sources[0])
    manifest = controller.load(path)
    manifest["views"].append(copy.deepcopy(manifest["views"][0]))
    controller.save(path, manifest)
    with pytest.raises(ValueError, match="duplicate view id"):
        sr_only_config(tmp_path, sr_sources)


def test_sr_only_rejects_repeated_camera_under_distinct_pose_ids(tmp_path):
    paths = write_sr_camera_sources(tmp_path, [85, 17.71809967124576], [300, 250], poses=2)
    path = Path(paths[0])
    manifest = controller.load(path)
    manifest["views"][1]["camera"] = copy.deepcopy(manifest["views"][0]["camera"])
    controller.save(path, manifest)
    with pytest.raises(ValueError, match="Duplicate.*camera poses"):
        sr_only_config(tmp_path, paths, cameras_per_target=2)


def test_sr_only_rejects_different_camera_for_samples_of_one_pose(tmp_path):
    paths = write_sr_camera_sources(tmp_path, [85, 17.71809967124576], [300, 250], samples=2)
    path = Path(paths[0])
    manifest = controller.load(path)
    manifest["views"][1]["camera"]["T"][0] += 1
    controller.save(path, manifest)
    with pytest.raises(ValueError, match="Inconsistent.*camera samples"):
        sr_only_config(tmp_path, paths, samples_per_pose=2)


def test_sr_only_resolves_manifest_paths_relative_to_configuration(tmp_path, sr_sources):
    relative = [str(Path(path).relative_to(tmp_path)) for path in sr_sources]
    protocol = sr_only_config(tmp_path, relative)
    assert protocol["sr_camera_manifests"] == sr_sources
    assert [item["path"] for item in protocol["sr_camera_manifest_identities"]] == sr_sources


def install_sr_assets(monkeypatch, tmp_path, protocol, *, iteration=120800):
    import torch

    for key in ("source_path", "vlm_model_path", "dloral_root", "dloral_sd_path"):
        Path(protocol[key]).mkdir(parents=True, exist_ok=True)
    for key in ("dsm_prior", "dloral_ckpt", "dloral_spynet"):
        Path(protocol[key]).write_bytes(b"model asset")
    (Path(protocol["source_path"]) / "points3D.ply").write_bytes(b"cached points")
    checkpoint = Path(protocol["base_checkpoint"])
    checkpoint.parent.mkdir()
    torch.save(({"model": "data"}, iteration), checkpoint)
    checkout = tmp_path / "sr_dependencies"
    for relative in ("submodules/MoGe/idu_depth.py", "scripts/wait_for_idle_gpu.py",
                     "scripts/prepare_scene_zoom_shards.py"):
        path = checkout / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(controller, "REPO_ROOT", checkout)


def test_sr_only_asset_gate_omits_only_flux_assets(tmp_path, sr_sources, monkeypatch):
    protocol = sr_only_config(tmp_path, sr_sources)
    install_sr_assets(monkeypatch, tmp_path, protocol)
    controller.check_assets(protocol)
    Path(protocol["dloral_ckpt"]).unlink()
    with pytest.raises(FileNotFoundError, match="dloral_ckpt"):
        controller.check_assets(protocol)


def test_sr_only_checks_actual_parent_iteration_before_dispatch(tmp_path, sr_sources, monkeypatch):
    from scripts import idle_dispatch

    protocol = sr_only_config(tmp_path, sr_sources)
    install_sr_assets(monkeypatch, tmp_path, protocol, iteration=120799)
    monkeypatch.setattr(idle_dispatch, "run_jobs", lambda *args, **kwargs: pytest.fail("Unexpected dispatch"))
    with pytest.raises(ValueError, match="base_checkpoint iteration 120799.*base_iterations=120800"):
        controller.execute(protocol)
    assert not (Path(protocol["output_dir"]) / "run_status.json").exists()


def test_sr_only_refuses_changed_parent_checkpoint_on_resume(tmp_path, sr_sources, monkeypatch):
    protocol = sr_only_config(tmp_path, sr_sources)
    checkpoint = Path(protocol["base_checkpoint"])
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"native low-angle GS")
    calls, _ = install_fake_sr(monkeypatch, protocol)
    controller.execute(protocol)
    calls.clear()
    checkpoint.write_bytes(b"different native low-angle GS")
    with pytest.raises(ValueError, match="verified G0 checkpoint changed"):
        controller.execute(protocol)
    assert calls == []


@pytest.mark.parametrize("key,value", [
    ("enabled", 1), ("enabled", "true"), ("depth_weight", True),
    ("depth_weight", 0), ("coverage_weight", -1), ("guard_weight", float("inf")),
    ("stage2_scale", 0), ("depth_huber", float("nan")), ("alpha_min", 0),
    ("alpha_min", 1.01), ("warmup", -1), ("warmup", 1.5), ("warmup", True),
    ("guard_sample", 0), ("guard_sample", False), ("guard_clearance", -1),
    ("guard_sigma", -1), ("min_confidence", -0.01), ("min_normal_z", 1.01),
    ("max_height_jump", 0), ("min_view_cos", True), ("border", -1),
    ("max_init_points", True), ("max_init_points", 0), ("init_mode", "unknown"),
    ("cache_dir", ""), ("cache_dir", 1),
])
def test_geometry_configuration_rejects_boundaries(tmp_path, key, value):
    # save() deliberately rejects NaN; write raw JSON to exercise the config gate.
    if isinstance(value, float) and not math.isfinite(value):
        protocol = resolve(tmp_path)
        configured = controller.load(Path(protocol["config_path"]))
        configured["dsm_geometry"] = {key: value}
        Path(protocol["config_path"]).write_text(json.dumps(configured))
        with pytest.raises(ValueError, match="dsm_geometry." + key):
            controller.resolve_config(SimpleNamespace(config=Path(protocol["config_path"]),
                source_path=None, output_dir=None, base_checkpoint=None, gpu_indices=None))
    else:
        with pytest.raises(ValueError, match="dsm_geometry." + key):
            resolve(tmp_path, dsm_geometry={key: value})


def test_geometry_defaults_and_private_cache_resolution(tmp_path):
    protocol = resolve(tmp_path, dsm_geometry={"enabled": True, "warmup": 0, "border": 0,
        "guard_clearance": 0, "guard_sigma": 0, "alpha_min": 1,
        "min_confidence": 0, "min_normal_z": 1, "min_view_cos": 0})
    geometry = protocol["dsm_geometry"]
    assert geometry["max_init_points"] == 65536
    assert geometry["init_mode"] == "surface_coverage"
    assert geometry["cache_dir"] == str(Path(protocol["output_dir"]) / "dsm_geometry_targets")
    assert not Path(geometry["cache_dir"]).exists()
    custom = resolve(tmp_path, dsm_geometry={"enabled": True, "cache_dir": "shared/targets"})
    assert custom["dsm_geometry"]["cache_dir"] == str(tmp_path / "shared/targets")
    assert not (tmp_path / "shared").exists()


@pytest.mark.parametrize("location", ["dataset", "checkout", "file"])
def test_geometry_cache_cannot_write_inputs(tmp_path, location):
    cache = {"dataset": tmp_path / "source_path/targets",
             "checkout": controller.REPO_ROOT / "targets", "file": tmp_path / "not-a-dir"}[location]
    if location == "file":
        cache.write_bytes(b"not a directory")
    with pytest.raises(ValueError, match="dsm_geometry.cache_dir"):
        resolve(tmp_path, dsm_geometry={"enabled": True, "cache_dir": str(cache)})


@pytest.mark.parametrize("mode", ["full", "curriculum_only", "sr_only"])
def test_geometry_plan_covers_every_requested_training_stage(tmp_path, sr_sources, mode):
    options = {"dsm_geometry": {"enabled": True, "depth_weight": .13,
                               "cache_dir": str(tmp_path / "shared")}, "max_zoom": 2}
    if mode == "sr_only":
        protocol = sr_only_config(tmp_path, sr_sources, **options)
    elif mode == "curriculum_only":
        protocol = continuation_config(tmp_path, **options)
    else:
        protocol = resolve(tmp_path, **options)
    plan = controller.training_plan(protocol)
    commands = [(item["stage"], item.get("train_command", item.get("command")))
                for item in plan if item["stage"] != "final_evaluation"]
    for stage, command in commands:
        if command is None:
            continue
        assert "--dsm_geometry" in command and "--no_dsm_surface" in command
        assert command[command.index("--dsm_prior") + 1] == protocol["dsm_prior"]
        assert command[command.index("--lambda_dsm_depth") + 1] == "0.13"
        assert command[command.index("--dsm_depth_cache") + 1] == str(tmp_path / "shared")
        assert ("--dsm_init_mode" in command) == (stage == "g0")
        assert ("--dsm_max_init_points" in command) == (stage == "g0")
        if stage != "g0":
            assert command[command.index("--rasterizer_backend") + 1] == "diff_gauss"
            assert command[command.index("--native_density_mode") + 1] == "baseline"
    assert not any(item["stage"] == "sr4" for item in plan)


def test_geometry_explicit_recipe_overrides_base_profile(tmp_path, monkeypatch):
    checkout = tmp_path / "profile_checkout"
    controller.save(checkout / "configs/stage1_dsm.json",
                    {"arguments": ["--dsm_surface", "--dsm_max_init_points", "19"]})
    monkeypatch.setattr(controller, "REPO_ROOT", checkout)
    protocol = resolve(tmp_path, dsm_geometry={"enabled": True, "max_init_points": 65536})
    command = controller.base_command(protocol)
    assert "--no_dsm_surface" in command and "--dsm_surface" not in command
    positions = [index for index, value in enumerate(command) if value == "--dsm_max_init_points"]
    assert [command[index + 1] for index in positions] == ["19", "65536"]


def test_disabled_geometry_preserves_historical_commands_and_reuse(tmp_path, completed_course):
    protocol = completed_course
    historical = copy.deepcopy(protocol)
    historical.pop("dsm_geometry")
    source = Path(protocol["output_dir"])
    controller.save(source / "protocol.json", historical)
    checkpoint = Path(protocol["base_checkpoint"])
    manifest = source / "manifest.json"
    for command in (controller.base_command,):
        assert command(protocol) == command(historical)
    assert controller.native_command(protocol, 0, checkpoint, manifest) == controller.native_command(
        historical, 0, checkpoint, manifest)
    assert controller.native_sr_command(protocol, 1, checkpoint, manifest) == controller.native_sr_command(
        historical, 1, checkpoint, manifest)
    reused = reuse_config(tmp_path, protocol, dsm_geometry={"enabled": False, "warmup": 0})
    assert len(reused["curriculum_reuse"]["episodes"]) == 5


def write_geometry_receipt(protocol, checkpoint, *, stage2, start_iteration):
    checkpoint = Path(checkpoint)
    end = int(checkpoint.stem.removeprefix("chkpnt"))
    config = {option: protocol["dsm_geometry"][key] for key, option in controller.GEOMETRY_OPTIONS.items()}
    steps = end - start_iteration
    receipt = {
        "schema_version": 1, "enabled": True, "scope": "since_process_start", "stage2": stage2,
        "prior": {"path": protocol["dsm_prior"], "sha256": controller.digest(Path(protocol["dsm_prior"]))},
        "config": config,
        "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "target_algorithm": "dsm-camera-z-triangles-v1", "steps": steps, "optimizer_steps": steps - 1,
        "supported_steps": {term: steps for term in ("depth", "coverage", "guard")},
        "supported_optimizer_steps": {term: steps - 1 for term in ("depth", "coverage", "guard")},
        "iteration_start": start_iteration + 1, "iteration_end": end,
        "loss_sums": {"depth": 1.0, "coverage": 0.0, "guard": 0.0},
        "loss_means": {"depth": 1.0 / steps, "coverage": 0.0, "guard": 0.0},
        "optimizer_loss_sums": {"depth": 1.0, "coverage": 0.0, "guard": 0.0},
        "cache": {"directory": protocol["dsm_geometry"]["cache_dir"]},
    }
    path = checkpoint.parent / "dsm_geometry_summary.json"
    controller.save(path, receipt)
    return receipt


@pytest.fixture
def geometry_output(tmp_path):
    protocol = resolve(tmp_path, dsm_geometry={"enabled": True})
    Path(protocol["dsm_prior"]).write_bytes(b"registered fixed DSM")
    checkpoint = Path(protocol["base_checkpoint"])
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"actual checkpoint identity")
    write_geometry_receipt(protocol, checkpoint, stage2=False, start_iteration=0)
    return protocol, checkpoint


def test_geometry_receipt_records_actual_support_not_positive_loss(geometry_output):
    protocol, checkpoint = geometry_output
    record = controller.validate_geometry_summary(protocol, checkpoint, stage2=False, start_iteration=0)
    assert record["summary"]["supported_optimizer_steps"]["guard"] == 29999
    assert record["summary"]["loss_sums"]["guard"] == 0
    assert record["sha256"] == controller.digest(Path(record["path"]))


@pytest.mark.parametrize("pollution", [
    "missing", "empty", "flag_only", "zero_updates", "final_forward_only", "depth",
    "coverage", "guard", "overcount", "prior", "config", "digest", "cache", "stage2",
    "start", "end", "boolean_support",
])
def test_geometry_rejects_incomplete_actual_outputs(geometry_output, pollution):
    protocol, checkpoint = geometry_output
    path = checkpoint.parent / "dsm_geometry_summary.json"
    receipt = controller.load(path)
    if pollution == "missing":
        path.unlink()
    else:
        if pollution == "empty":
            receipt = {}
        elif pollution == "flag_only":
            receipt = {"enabled": True, "depth_flag_count": 30000, "coverage_flag_count": 30000,
                       "guard_flag_count": 30000}
        elif pollution == "zero_updates":
            receipt["optimizer_steps"] = 0
        elif pollution == "final_forward_only":
            receipt["supported_optimizer_steps"] = {"depth": 0, "coverage": 0, "guard": 0}
        elif pollution in ("depth", "coverage", "guard"):
            receipt["supported_optimizer_steps"][pollution] = 0
        elif pollution == "overcount":
            receipt["supported_optimizer_steps"]["guard"] = 30000
        elif pollution == "boolean_support":
            receipt["supported_optimizer_steps"]["depth"] = True
        elif pollution == "prior":
            Path(protocol["dsm_prior"]).write_bytes(b"changed fixed DSM")
        elif pollution == "config":
            receipt["config"]["lambda_dsm_depth"] = .051
        elif pollution == "digest":
            receipt["config_sha256"] = "not-the-configuration"
        elif pollution == "cache":
            receipt["cache"]["directory"] = "/someone-elses-cache"
        elif pollution == "stage2":
            receipt["stage2"] = True
        elif pollution == "start":
            receipt["iteration_start"] = 2
        elif pollution == "end":
            receipt["iteration_end"] = 29999
        controller.save(path, receipt)
    with pytest.raises((ValueError, FileNotFoundError), match="geometry|summary"):
        controller.validate_geometry_summary(protocol, checkpoint, stage2=False, start_iteration=0)


def enable_completed_geometry_course(protocol):
    protocol["dsm_geometry"]["enabled"] = True
    protocol["dsm_geometry"]["cache_dir"] = str(Path(protocol["output_dir"]) / "dsm_geometry_targets")
    Path(protocol["dsm_prior"]).write_bytes(b"registered DSM")
    source = Path(protocol["output_dir"])
    state = controller.load(source / "run_status.json")
    state["dsm_geometry"] = {}
    base = Path(protocol["base_checkpoint"])
    write_geometry_receipt(protocol, base, stage2=False, start_iteration=0)
    state["dsm_geometry"]["stage1_base"] = controller.validate_geometry_summary(
        protocol, base, stage2=False, start_iteration=0)
    controller.save(source / "monitors/stage1_base/dispatch.json",
        {"jobs": [{"status": "completed", "command": controller.base_command(protocol)}]})
    checkpoint = base
    for record in state["episodes"]:
        index = record["episode"]
        final = Path(record["output_checkpoint"])
        start = protocol["base_iterations"] + index * protocol["idu_steps_per_episode"]
        write_geometry_receipt(protocol, final, stage2=True, start_iteration=start)
        geometry = controller.validate_geometry_summary(protocol, final, stage2=True, start_iteration=start)
        key = f"native_e{index:02d}_{record['elevation']:02g}"
        state["dsm_geometry"][key] = geometry
        record["dsm_geometry"] = geometry
        controller.save(source / "monitors" / key / "dispatch.json", {"jobs": [{
            "status": "completed", "command": controller.native_command(
                protocol, index, checkpoint, Path(record["teacher_manifest"]))}]})
        checkpoint = final
    controller.save(source / "run_status.json", state)
    controller.save(source / "protocol.json", protocol)


@pytest.mark.parametrize("change", ["enabled", "depth_weight", "warmup", "init_mode", "max_init_points"])
def test_geometry_reuse_rejects_recipe_mismatch(tmp_path, completed_course, change):
    enable_completed_geometry_course(completed_course)
    values = {"enabled": False, "depth_weight": .1, "warmup": 0,
              "init_mode": "replace_budgeted", "max_init_points": 1024}
    with pytest.raises(ValueError, match="dsm_geometry recipe"):
        reuse_config(tmp_path, completed_course, dsm_geometry={"enabled": True, change: values[change]})


def test_geometry_reuse_checks_actual_saved_receipts(tmp_path, completed_course):
    enable_completed_geometry_course(completed_course)
    protocol = reuse_config(tmp_path, completed_course, dsm_geometry={"enabled": True})
    assert len(protocol["curriculum_reuse"]["episodes"]) == 5
    record = protocol["curriculum_reuse"]["episodes"][2]["dsm_geometry"]
    path = Path(record["path"])
    receipt = controller.load(path)
    receipt["supported_optimizer_steps"]["guard"] = 0
    controller.save(path, receipt)
    with pytest.raises(ValueError, match="supported_optimizer_steps"):
        reuse_config(tmp_path, completed_course, dsm_geometry={"enabled": True})


def test_geometry_sr_execution_refuses_missing_actual_output(tmp_path, sr_sources, monkeypatch):
    protocol = sr_only_config(tmp_path, sr_sources, dsm_geometry={"enabled": True})
    Path(protocol["dsm_prior"]).write_bytes(b"fixed registered DSM")
    initial = Path(protocol["base_checkpoint"])
    initial.parent.mkdir(parents=True, exist_ok=True)
    initial.write_bytes(b"native geometry parent")
    write_geometry_receipt(protocol, initial, stage2=True, start_iteration=110800)
    calls, _ = install_fake_sr(monkeypatch, protocol)
    with pytest.raises(FileNotFoundError, match="dsm_geometry_summary"):
        controller.execute(protocol)
    state = controller.load(Path(protocol["output_dir"]) / "run_status.json")
    assert state["status"] == "failed"
    assert "sr2_training" not in state["completed"]
    assert not any(name == "evaluate_stage1.py" for name, _ in calls)


def test_geometry_sr_execution_records_actual_output_and_refuses_mutation(tmp_path, sr_sources, monkeypatch):
    protocol = sr_only_config(tmp_path, sr_sources, dsm_geometry={"enabled": True})
    Path(protocol["dsm_prior"]).write_bytes(b"fixed registered DSM")
    initial = Path(protocol["base_checkpoint"])
    initial.parent.mkdir(parents=True, exist_ok=True)
    initial.write_bytes(b"native geometry parent")
    write_geometry_receipt(protocol, initial, stage2=True, start_iteration=110800)
    install_fake_sr(monkeypatch, protocol, geometry_receipts=True)
    controller.execute(protocol)
    state_path = Path(protocol["output_dir"]) / "run_status.json"
    state = controller.load(state_path)
    actual = state["dsm_geometry"]["sr2_training"]
    assert state["sr2"]["dsm_geometry"] == actual
    assert actual["summary"]["optimizer_steps"] == 63
    assert actual["summary"]["supported_optimizer_steps"]["guard"] == 63
    state["dsm_geometry"]["sr2_training"]["sha256"] = "mutated receipt"
    controller.save(state_path, state)
    with pytest.raises(ValueError, match="receipt changed or missing"):
        controller.execute(protocol)


def test_geometry_base_execution_refuses_missing_actual_output(tmp_path, monkeypatch):
    from scripts import idle_dispatch

    protocol = resolve(tmp_path, curriculum_only=True, dsm_geometry={"enabled": True})
    Path(protocol["dsm_prior"]).write_bytes(b"fixed registered DSM")
    checkpoint = Path(protocol["base_checkpoint"])

    def dispatch(jobs, **kwargs):
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(b"checkpoint without actual geometry evidence")
        return []

    monkeypatch.setattr(controller, "check_assets", lambda _: None)
    monkeypatch.setattr(idle_dispatch, "run_jobs", dispatch)
    with pytest.raises(FileNotFoundError, match="dsm_geometry_summary"):
        controller.execute(protocol)
    state = controller.load(Path(protocol["output_dir"]) / "run_status.json")
    assert state["status"] == "failed"
    assert "stage1_base" not in state["completed"]
    assert not state["episodes"]


def test_geometry_incoming_checkpoint_name_need_not_encode_iteration(geometry_output):
    protocol, checkpoint = geometry_output
    renamed = checkpoint.with_name("selected_model.pth")
    checkpoint.rename(renamed)
    protocol["base_checkpoint"] = str(renamed)
    record = controller.validate_geometry_summary(protocol, renamed, stage2=False, start_iteration=0)
    assert record["summary"]["iteration_end"] == protocol["base_iterations"]


def test_disabled_historical_request_identity_still_resumes(tmp_path, sr_sources, monkeypatch):
    protocol = sr_only_config(tmp_path, sr_sources)
    checkpoint = Path(protocol["base_checkpoint"])
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"historical native model")
    install_fake_sr(monkeypatch, protocol)
    controller.execute(protocol)
    root = Path(protocol["output_dir"])
    historical = dict(protocol)
    historical.pop("dsm_geometry")
    expected = hashlib.sha256(json.dumps(historical, sort_keys=True, allow_nan=False).encode()).hexdigest()
    assert controller.load(root / "run_status.json")["request_sha256"] == expected
    controller.execute(protocol)

"""
Synthetic Industrial Multi-Camera Scene Generator (Blender)
============================================================

Generates a synthetic multi-camera industrial monitoring scene in
Blender, producing per-camera renders and ground-truth annotations
suitable for evaluating LMV-Fuse on industrial data without requiring
real multi-camera factory footage (which is not publicly available).

Scene composition:
- Factory floor (10m x 10m flat plane with industrial texture)
- K cameras (default K=7, matching WildTrack layout) mounted at ceiling
  height with inward-pointing orientations
- Steel plate targets with NEU-DET-style defects (crazing, inclusion,
  patches, pitted_surface, rolled-in_scale, scratches) placed randomly
  on the floor
- Workers (humanoid mannequins) wearing hardhats in GDUT-HWD colors
  (blue, white, yellow, red, none), placed randomly as occupancy
  targets
- Overhead industrial lighting with shadow casting

Outputs (per frame):
- cam_{i}/rgb_{t:06d}.png        RGB render for camera i
- cam_{i}/calibration.json       K, R, t for camera i
- gt/ground_plane_occ_{t:06d}.png  Binary ground-plane occupancy map
- gt/targets_{t:06d}.json         List of (x, y, class, defect) targets

Usage (requires Blender 4.x):
    blender --background --python blender_industrial_scene.py -- \\
            --K 7 --num_frames 100 --output_dir ./synth_industrial

Notes:
- NOT runnable in the paper repository sandbox (no bpy module).
- Intended to be dropped into a Blender-capable machine for week 5
  synthetic industrial experiments.
- Defect textures are expected to be pre-rendered from the NEU-DET
  dataset and placed in ./textures/neudet/ (see download_neudet.sh
  for instructions).
- The script uses Cycles renderer with 64 samples per pixel for fast
  generation; bump to 256+ for publication-quality renders.
"""
import argparse
import json
import math
import os
import random
import sys


# --------------------------------------------------------------------------
# Scene configuration
# --------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "floor_size_m": 10.0,
    "camera_height_m": 3.5,
    "num_cameras": 7,
    "num_workers": 6,
    "num_defect_plates": 12,
    "num_frames": 100,
    "frame_dt_seconds": 0.1,        # 10 Hz
    "render_resolution": (960, 540),
    "cycles_samples": 64,
    "ground_plane_grid": (20, 20),  # H_g x W_g for occupancy supervision
}

NEU_DET_CLASSES = [
    "crazing", "inclusion", "patches",
    "pitted_surface", "rolled-in_scale", "scratches",
]

HARDHAT_COLORS = {
    "blue":   (0.1, 0.2, 0.9, 1.0),
    "white":  (0.95, 0.95, 0.95, 1.0),
    "yellow": (1.0, 0.85, 0.0, 1.0),
    "red":    (0.9, 0.15, 0.15, 1.0),
    "none":   None,
}


# --------------------------------------------------------------------------
# Blender scene construction (only runs inside Blender)
# --------------------------------------------------------------------------

def build_scene(cfg):
    """Construct the base scene: floor, lights, cameras."""
    import bpy

    # Clear default scene
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # Renderer settings
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = cfg["cycles_samples"]
    scene.render.resolution_x = cfg["render_resolution"][0]
    scene.render.resolution_y = cfg["render_resolution"][1]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    # Floor
    floor_size = cfg["floor_size_m"]
    bpy.ops.mesh.primitive_plane_add(size=floor_size, location=(0, 0, 0))
    floor = bpy.context.active_object
    floor.name = "FactoryFloor"
    _assign_floor_material(floor)

    # Overhead light
    bpy.ops.object.light_add(type="AREA", location=(0, 0, 6))
    light = bpy.context.active_object
    light.data.energy = 500
    light.data.size = floor_size * 0.8
    light.name = "OverheadLight"

    # Cameras: place K cameras around perimeter, looking inward
    cameras = []
    K = cfg["num_cameras"]
    R = floor_size * 0.55
    H = cfg["camera_height_m"]
    for i in range(K):
        angle = 2.0 * math.pi * i / K
        cx = R * math.cos(angle)
        cy = R * math.sin(angle)
        cz = H
        bpy.ops.object.camera_add(location=(cx, cy, cz))
        cam = bpy.context.active_object
        cam.name = f"cam_{i}"
        # Point inward + slightly downward
        _look_at(cam, target=(0, 0, 0.5))
        cam.data.lens = 28.0   # ~65deg horizontal FOV
        cameras.append(cam)

    return cameras


def _look_at(obj, target):
    """Orient obj to look at target position using Blender's to_track_quat."""
    import mathutils
    loc = mathutils.Vector(obj.location)
    tgt = mathutils.Vector(target)
    direction = tgt - loc
    rot_quat = direction.to_track_quat("-Z", "Y")
    obj.rotation_euler = rot_quat.to_euler()


def _assign_floor_material(obj):
    import bpy
    mat = bpy.data.materials.new(name="FloorMat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.35, 0.35, 0.37, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.8
    obj.data.materials.append(mat)


def place_defect_plates(cfg, rng):
    """
    Place steel plates with NEU-DET defect textures at random ground
    positions. Each plate is a small (30cm x 30cm) quad with a texture
    sampled from one of the NEU-DET classes.
    """
    import bpy
    targets = []
    floor_half = cfg["floor_size_m"] / 2 - 0.5
    for _ in range(cfg["num_defect_plates"]):
        x = rng.uniform(-floor_half, floor_half)
        y = rng.uniform(-floor_half, floor_half)
        defect_class = rng.choice(NEU_DET_CLASSES)
        bpy.ops.mesh.primitive_plane_add(size=0.3, location=(x, y, 0.01))
        plate = bpy.context.active_object
        plate.name = f"defect_{defect_class}_{len(targets)}"
        _assign_defect_texture(plate, defect_class)
        targets.append({
            "type": "defect",
            "class": defect_class,
            "world_xy": (x, y),
        })
    return targets


def _assign_defect_texture(obj, defect_class):
    import bpy
    tex_path = f"./textures/neudet/{defect_class}/sample.jpg"
    mat = bpy.data.materials.new(name=f"DefectMat_{defect_class}")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf and os.path.exists(tex_path):
        tex_node = nt.nodes.new("ShaderNodeTexImage")
        tex_node.image = bpy.data.images.load(tex_path)
        nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    obj.data.materials.append(mat)


def place_workers(cfg, rng):
    """
    Place humanoid mannequins with randomly-colored hardhats. Uses
    Blender's primitive shapes as a placeholder; replace with actual
    humanoid models (e.g., MakeHuman exports) for realistic renders.
    """
    import bpy
    workers = []
    floor_half = cfg["floor_size_m"] / 2 - 0.8
    for i in range(cfg["num_workers"]):
        x = rng.uniform(-floor_half, floor_half)
        y = rng.uniform(-floor_half, floor_half)
        # Body: cylinder height 1.7m, radius 0.2m
        bpy.ops.mesh.primitive_cylinder_add(
            radius=0.2, depth=1.7, location=(x, y, 0.85),
        )
        body = bpy.context.active_object
        body.name = f"worker_body_{i}"

        # Hardhat: sphere on top
        hat_color_name = rng.choice(list(HARDHAT_COLORS.keys()))
        if hat_color_name != "none":
            bpy.ops.mesh.primitive_uv_sphere_add(
                radius=0.13, location=(x, y, 1.78),
            )
            hat = bpy.context.active_object
            hat.name = f"worker_hardhat_{hat_color_name}_{i}"
            _assign_solid_color(hat, HARDHAT_COLORS[hat_color_name])

        workers.append({
            "type": "worker",
            "hardhat_color": hat_color_name,
            "world_xy": (x, y),
        })
    return workers


def _assign_solid_color(obj, rgba):
    import bpy
    mat = bpy.data.materials.new(name="SolidMat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
    obj.data.materials.append(mat)


# --------------------------------------------------------------------------
# Rendering and ground-truth export
# --------------------------------------------------------------------------

def render_frame(cfg, cameras, frame_idx, output_dir):
    """Render one frame from each camera and save RGB + calibration."""
    import bpy
    scene = bpy.context.scene

    for i, cam in enumerate(cameras):
        scene.camera = cam
        cam_dir = os.path.join(output_dir, f"cam_{i}")
        os.makedirs(cam_dir, exist_ok=True)
        scene.render.filepath = os.path.join(
            cam_dir, f"rgb_{frame_idx:06d}.png",
        )
        bpy.ops.render.render(write_still=True)

        # Export calibration on first frame only
        if frame_idx == 0:
            calib = _extract_calibration(cam, scene)
            with open(os.path.join(cam_dir, "calibration.json"), "w") as f:
                json.dump(calib, f, indent=2)


def _extract_calibration(cam, scene):
    """Extract 3x3 intrinsics K and 3x4 extrinsics [R | t] from Blender."""
    import mathutils

    # Intrinsics from lens parameters
    f_mm = cam.data.lens
    sensor_w = cam.data.sensor_width
    sensor_h = cam.data.sensor_height
    res_x = scene.render.resolution_x
    res_y = scene.render.resolution_y
    fx = f_mm / sensor_w * res_x
    fy = f_mm / sensor_h * res_y
    cx = res_x / 2.0
    cy = res_y / 2.0
    K = [
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0],
    ]

    # Extrinsics (world-to-camera)
    # Blender cameras look down -Z, so a basis flip is required.
    cam_mat = cam.matrix_world
    R_bcam = cam_mat.to_3x3().transposed()
    t_bcam = -R_bcam @ mathutils.Vector(cam_mat.translation)

    # Flip from Blender (-Z look, Y up) to standard (+Z look, Y down)
    R_flip = mathutils.Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1)))
    R = R_flip @ R_bcam
    t = R_flip @ t_bcam

    return {
        "K": K,
        "R": [list(row) for row in R],
        "t": list(t),
        "world_center": list(cam.location),
    }


def export_ground_truth(cfg, targets, frame_idx, output_dir):
    """Export per-frame ground-truth occupancy and target list."""
    gt_dir = os.path.join(output_dir, "gt")
    os.makedirs(gt_dir, exist_ok=True)

    # Save target list
    with open(os.path.join(gt_dir, f"targets_{frame_idx:06d}.json"), "w") as f:
        json.dump(targets, f, indent=2)

    # Save ground-plane occupancy as a simple JSON (renderer-independent);
    # a PNG version can be produced downstream.
    H_g, W_g = cfg["ground_plane_grid"]
    floor = cfg["floor_size_m"]
    occ = [[0 for _ in range(W_g)] for _ in range(H_g)]
    for t in targets:
        x, y = t["world_xy"]
        # Map from world coordinates to grid indices
        gx = int((x + floor / 2) / floor * W_g)
        gy = int((y + floor / 2) / floor * H_g)
        if 0 <= gx < W_g and 0 <= gy < H_g:
            occ[gy][gx] = 1
    with open(os.path.join(gt_dir, f"occupancy_{frame_idx:06d}.json"), "w") as f:
        json.dump(occ, f)


def animate_workers(workers, frame_idx, dt):
    """
    Simple random-walk animation: each worker drifts by a small amount
    per frame. In a real deployment this would use MoCap or agent-based
    motion planning.
    """
    import bpy
    for i, w in enumerate(workers):
        obj_name = f"worker_body_{i}"
        if obj_name not in bpy.data.objects:
            continue
        obj = bpy.data.objects[obj_name]
        dx = random.gauss(0, 0.1) * dt * 10
        dy = random.gauss(0, 0.1) * dt * 10
        new_x = obj.location.x + dx
        new_y = obj.location.y + dy
        obj.location.x = new_x
        obj.location.y = new_y
        w["world_xy"] = (new_x, new_y)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    # Handle Blender's command-line argument format (-- separator)
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []

    parser = argparse.ArgumentParser()
    parser.add_argument("--K", type=int, default=DEFAULT_CONFIG["num_cameras"])
    parser.add_argument("--num_frames", type=int,
                        default=DEFAULT_CONFIG["num_frames"])
    parser.add_argument("--output_dir", type=str,
                        default="./synth_industrial")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--samples", type=int,
                        default=DEFAULT_CONFIG["cycles_samples"])
    args = parser.parse_args(argv)

    cfg = dict(DEFAULT_CONFIG)
    cfg["num_cameras"] = args.K
    cfg["num_frames"] = args.num_frames
    cfg["cycles_samples"] = args.samples

    rng = random.Random(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    # Build static scene once
    cameras = build_scene(cfg)
    defect_targets = place_defect_plates(cfg, rng)
    worker_targets = place_workers(cfg, rng)

    print(f"Built scene: {len(cameras)} cameras, "
          f"{len(defect_targets)} defects, {len(worker_targets)} workers")

    for frame_idx in range(cfg["num_frames"]):
        animate_workers(worker_targets, frame_idx, cfg["frame_dt_seconds"])
        all_targets = defect_targets + worker_targets
        render_frame(cfg, cameras, frame_idx, args.output_dir)
        export_ground_truth(cfg, all_targets, frame_idx, args.output_dir)
        print(f"Frame {frame_idx + 1}/{cfg['num_frames']} done")

    print(f"\nDone. Output at: {args.output_dir}")
    print("Per-camera folder structure:")
    print(f"  {args.output_dir}/cam_0/rgb_000000.png ... rgb_{cfg['num_frames']-1:06d}.png")
    print(f"  {args.output_dir}/cam_0/calibration.json")
    print(f"  {args.output_dir}/gt/targets_000000.json")
    print(f"  {args.output_dir}/gt/occupancy_000000.json")


if __name__ == "__main__":
    main()

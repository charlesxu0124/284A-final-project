"""Side-by-side rollout videos of the held-out folds: simulator, world models and particle baselines.

    python hybrid/make_videos.py --out <work>/videos --panels sim "3DWS=wm:ft_plain" "hybrid=wm:ft_solver" "PGRD-style=pt:pgrd" "spring-mass=pt:spring"

A panel is ``label=wm:<evaluation name>`` (latents saved by evaluate.py), ``label=wms:<evaluation name>`` (the same, with
the table outside the workspace box shaded by the shadow head, see shadow_head.py; ``wmt`` lets the head shade the whole table) or ``label=pt:<particle run>`` (rollout
of particles.py, drawn by particle_render.py). Outside the workspace box every panel shows the empty-table image.

``label=wmr:<evaluation name>`` is the whole scene: the world model's cloth, the table shaded by the shadow head, and the
kinematic arm model (Gaussians on the robot's links, sim/fit_rig.py of the 3D World Simulator) posed with the joint angles
that the joint head (sim/joint_head.py) reads from the predicted latent, so the whole robot is drawn, bases included.
--rig-particles draws the particle panels' robot with the same arm model, posed from the true frame's latent (the particle
models are given the robot).
"""
import argparse, json, subprocess
from pathlib import Path
import cv2
import h5py
import numpy as np
import torch
from evaluate import W, DATA, RUN0, LAT, GT, EVAL, PART, SET, VAL, Scene, WorldModel, render_gaussians, read_dense_z
from particle_render import BoundCloth, robot_of, empty_table_plates
from shadow_head import load_head, table_shadow, dark_plates

FONT = cv2.FONT_HERSHEY_SIMPLEX


def over(g, plate, V, K, H=480, Wd=640):
    if g is None or g["xyz"].shape[0] == 0:
        return plate
    fg, alpha = render_gaussians(g["xyz"], g["scale"], g["opacity"], g["rgb01"], V[None], K[None], Wd, H, quats=g["quat"])
    return (fg[0] + (1.0 - alpha[0]) * plate).clamp(0, 1)


def label(im, text):
    (w, h), _ = cv2.getTextSize(text, FONT, 0.6, 1)
    cv2.rectangle(im, (6, 6), (16 + w, 18 + h), (255, 255, 255), -1)
    cv2.putText(im, text, (11, 13 + h), FONT, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
    return im


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--panels", nargs="+", required=True)
    p.add_argument("--episodes", type=int, nargs="+", default=[183, 189, 195, 198] if not SET else VAL[:6])
    p.add_argument("--cams", type=int, nargs="+", default=[0, 3])
    p.add_argument("--start", type=int, default=4)
    p.add_argument("--width", type=int, default=384, help="width of one panel")
    p.add_argument("--tag", default="compare")
    p.add_argument("--shadow", default=f"{W}/hybrid/shadow_head/head.pth")
    p.add_argument("--rig", default=f"{W}/rig/yam.pt")
    p.add_argument("--joint-head", default=f"{RUN0}/joint_head.pt")
    p.add_argument("--rig-particles", action="store_true")
    a = p.parse_args()
    device = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    wm = WorldModel(f"{RUN0}/task_198", background=False)
    grid = json.load(open(f"{DATA}/grid.json"))
    plates = torch.from_numpy(empty_table_plates(f"{W}/hybrid/plates.npy")).to(device).float() / 255
    if any(":" in s and s.split("=")[1].split(":")[0] in ("wms", "wmt", "wmr") for s in a.panels):
        head = load_head(a.shadow, device)
        extent = torch.load(a.shadow, map_location="cpu")["extent"]
        dark = torch.from_numpy(dark_plates(f"{W}/hybrid/plates_dark.npy")).to(device).float() / 255
    panels = [(s.split("=")[0], *s.split("=")[1].split(":")) if "=" in s else ("simulator", "sim", "") for s in a.panels]
    ph = a.width * 3 // 4
    arms_at = None
    if a.rig_particles or any(kind == "wmr" for _, kind, _ in panels):
        import sys, os
        sys.path.insert(0, os.path.join(os.environ.get("WS_ROOT", "/home/jimmy/robopil/jimmy/3dws_final"), "sim"))
        import mujoco
        import cloth_arms as ca
        from fit_rig import arm_bodies, body_poses, posed
        from joint_head import JointHead
        jh = JointHead(a.joint_head, device)
        rig = torch.load(a.rig, map_location=device, weights_only=False)["rig"]
        mj, arms = ca.build("fold")
        dj = mujoco.MjData(mj)
        bodies = arm_bodies(mj)
        mirror = np.array([arm["fingers"][1] for arm in arms])

        def arms_at(z):
            """The kinematic arm model posed from what the joint head reads in latent z."""
            q = jh(z)
            dj.qpos[jh.qadr], dj.qpos[mirror] = q, -q[[6, 13]]
            mujoco.mj_kinematics(mj, dj)
            return posed(rig, *body_poses(mj, dj, bodies, device))

    def join(x, y):
        return {k: torch.cat((x[k], y[k].reshape(-1, *x[k].shape[1:]))) for k in ("xyz", "scale", "opacity", "rgb01", "quat")}

    for e in a.episodes:
        scene = Scene(e, grid["bbox"], device)
        with h5py.File(f"{LAT}/episode_{e}_latents.h5", "r") as f:
            z_true = read_dense_z(f)
        verts = torch.from_numpy(np.load(f"{GT}/episode_{e}.npz")["verts"]).to(device)
        src = {}
        for name, kind, key in panels:
            if kind in ("wm", "wms", "wmt", "wmr"):
                src[name] = np.load(f"{EVAL}/{key}/latents_ep{e}.npy", mmap_mode="r")  # frames start..end
            elif kind == "pt":
                r = np.load(f"{PART}/{key}/rollout.npz")
                src[name] = torch.from_numpy(r["x"][list(r["episodes"]).index(e)]).to(device)
        bound = BoundCloth(wm.decode(z_true[0]), verts[0])
        path = out / f"{a.tag}_ep{e}.mp4"
        writer = None
        for t in range(a.start, len(verts)):
            robot = None
            posed_arms = {}
            rows = []
            for c in a.cams:
                V, K = scene.cam(c, t)
                row = []
                for name, kind, key in panels:
                    if kind == "sim":
                        im = scene.image(c, t)
                    elif kind in ("wm", "wms", "wmt", "wmr"):
                        z = torch.from_numpy(np.array(src[name][t - a.start])).float().to(device)
                        plate = plates[c]
                        g = wm.decode(z)
                        if kind != "wm":
                            with torch.no_grad():
                                m = table_shadow(torch.sigmoid(head(z[None])[0]), V, K, extent)[..., None]
                            plate = plate * (1 - m) + dark[c] * m
                        if kind == "wmt" and g is not None:  # the head shades the whole table: leave out the model's own table layer
                            keep = (g["cls"] == 0) | (g["xyz"][:, 2] > 0.012)
                            g = {k: v[keep] for k, v in g.items()}
                        if kind == "wmr":  # the model's cloth + the kinematic arm model posed from the same predicted latent
                            if name not in posed_arms:
                                posed_arms[name] = arms_at(z)
                            keep = g["cls"] == 0
                            g = join({k: v[keep] for k, v in g.items()}, posed_arms[name])
                        im = over(g, plate, V, K)
                    else:
                        if robot is None:
                            robot = arms_at(z_true[t]) if a.rig_particles else robot_of(wm.decode(z_true[t]))
                        cloth = bound.at(src[name][t])
                        im = over(join(cloth, robot), plates[c], V, K)
                    im = cv2.resize((im * 255).byte().cpu().numpy(), (a.width, ph), interpolation=cv2.INTER_AREA)
                    row.append(label(np.ascontiguousarray(im), name) if c == a.cams[0] else im)
                rows.append(np.concatenate(row, 1))
            frame = np.concatenate(rows, 0)
            cv2.putText(frame, f"{(t - a.start) / 10:4.1f} s", (frame.shape[1] - 90, frame.shape[0] - 12), FONT, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
            if writer is None:
                writer = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{frame.shape[1]}x{frame.shape[0]}", "-r", "10", "-i", "-",
                                           "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(path)], stdin=subprocess.PIPE)
            writer.stdin.write(frame.tobytes())
            if t in (60, 120, 199) or (t > 199 and t % 100 == 99):
                cv2.imwrite(str(out / f"{a.tag}_ep{e}_t{t}.jpg"), frame[..., ::-1])
        writer.stdin.close()
        writer.wait()
        print(path, flush=True)


if __name__ == "__main__":
    main()

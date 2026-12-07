# Learning Cloth: a physics-guided 3D world model for robotic cloth folding

CS 284A final project report

## 1. Overview

Simulating cloth for robot learning pulls in two directions. Classical solvers (mass-spring, XPBD) are fast and physically structured but need tuning and miss effects they do not model. Learned models fit data but drift over long rollouts. Physics-Guided Residual Dynamics (PGRD) combines them for particles: a spring-mass solver gives a first guess and a network corrects it. Particle methods, however, only predict where the cloth is. They render it with fixed colours, so they cannot predict the robot, lighting or shadows.

The 3D World Simulator (3DWS) is the opposite kind of model: a learned world model that predicts a voxel latent of the *whole scene* and decodes it into 3D Gaussians that can be rendered from any camera. It predicts arms, cloth and shading together, but with nothing holding the cloth to physics its shape drifts.

This project puts a physics prior into the 3D world model.

**Contributions**

1. **A physics-guided 3D world model.** A cheap cloth solver runs beside 3DWS on the same robot actions. Its cloth is painted into the world model's voxel grid as extra input channels, together with the commanded gripper positions. The world model still predicts the entire scene. Relative to plain 3DWS this cuts cloth shape error by a quarter and raises image PSNR by 3.8 dB over 20-second rollouts.
2. **A shadow head.** A small network reads the predicted scene latent and outputs the table's shadow map over an area larger than the world model's workspace, so the arms' shadows are drawn across the whole table. Particle baselines draw no shadows.
3. **A comparison on one task** between classical solvers, a PGRD reimplementation, a learned-only particle model, plain 3DWS and our hybrid, with shared data, rollouts and metrics.

The principle of conditioning a learned model on a physics prior is PGRD's. What is new here is applying it to a whole-scene latent world model, as a hint rather than a residual, and adding the shadow head. We have not done a full literature check on this.

![Comparison at 11.6 s of a held-out fold](figures/comparison_ep198.jpg)

*Held-out episode 198 at 11.6 s, front and overhead cameras. Left to right: simulator, plain 3DWS, our method, PGRD-style particles, spring-mass particles. The world-model columns predict the arms and their shadows; the particle columns are given the true arms and have no shadows.*

## 2. Task and data

Two YAM robot arms fold a 0.30 m square cloth on a table in MuJoCo (the cloth is a 25 x 25 flex mesh). One light casts shadows. Four fixed cameras record every frame.

- 200 episodes of 200 frames at 10 Hz (20 s each); 180 for training, 20 held out.
- The action has 14 numbers: for each arm, the commanded gripper position and an open/closed flag.
- MuJoCo is the ground truth for every comparison.

## 3. Baselines

### 3.1 Classical simulation

Our first phase implemented and benchmarked classical solvers on a simpler 40 cm tabletop fold with prescribed grasps (code in the repository root, details in `HANDOFF.md`):

- **Mass-spring** with stretch, shear and bending springs, semi-implicit Euler.
- **XPBD** with compliant distance constraints swept over disjoint edge colours.
- A **fused Metal** GPU implementation of both, one kernel dispatch per control step.

| Solver | Single cloth, CPU | Batch 64, CPU | Batch 64, fused Metal |
|---|---|---|---|
| Mass-spring | 0.52 ms | 13.6k env steps/s | 1.39M env steps/s |
| XPBD | 1.06 ms | 18.4k env steps/s | 1.19M env steps/s |
| PGRD (first version) | 0.84 ms | 4.33k env steps/s | 28.7k env steps/s |

*8 x 8 mesh, Apple M5 Pro.* In that setting our first PGRD version lowered rollout error against an XPBD teacher from 1.95 mm (calibrated mass-spring) to 1.76 mm, at 40 to 50 times lower throughput than the fused classical solvers.

For the main experiment the simulation baseline is a **spring-mass cloth solved with XPBD**: a 25 x 25 particle sheet with stretch, shear and bend constraints, gravity, a table with friction and no self-contact. A gripper that closes near the cloth pins the nearest particle. Six parameters (shear and bend compliance, damping, friction, gripper lag, attach radius) are fitted to the training episodes.

### 3.2 PGRD-style particles

Our reimplementation of PGRD on this task: the solver above, plus a network over the cloth's vertex grid that adds a bounded velocity correction to every free particle at each step. It is trained on multi-step rollouts with gradients through the correction. This is not the authors' code, it trains on perfect simulated particle tracks rather than real tracked points, and its validation error was still fluctuating when training stopped.

### 3.3 Learned-only particles

The same network with the solver's constraints removed (inertia plus the network). This shows what the physics contributes.

### 3.4 Plain 3DWS

The 3D World Simulator with no physics. A sparse 3D autoencoder encodes each frame into an 8-channel latent on a 64 x 64 x 40 voxel grid covering a 0.59 m workspace box, and decodes latents to 3D Gaussians. A 3D U-Net predicts the next latent from the previous four and the action. For a fair comparison the plain model receives the same additional training as our method.

### How particle methods are rendered

Following PGRD, the first frame's cloth Gaussians ride on the particles with fixed colour. The true robot is supplied at every frame, drawn over an image of the empty table.

## 4. Our method

![Shadow head effect](figures/shadow_ep183.jpg)

*Held-out episode 183. Fourth column: the shadow head extends the arms' shadows beyond the world model's workspace box (third column, where they are cut off).*

### 4.1 Physics prior

The PGRD-style particle model of section 3.2 is rolled out open loop from the first frame of each episode, driven only by the actions. On held-out episodes its particles are on average 7.5 mm from the truth.

### 4.2 Painting the prior into the voxel grid

At every frame the prior's particle sheet is upsampled and splatted into the world model's grid as extra channels:

| Channels | Meaning |
|---|---|
| occupancy (1) | how much cloth is in each cell |
| velocity (3) | how that cloth is moving |
| material coordinates (6) | which part of the cloth is in the cell |
| gripper (4) | a blob at each gripper's lag-filtered commanded position, and whether it is closed |

### 4.3 Hybrid dynamics

The 3DWS U-Net gains two convolutions that read these channels, one into the first block and one onto the latent. Both are initialised to zero, so training starts from exactly the plain world model and learns how far to trust the hint. The hint is supplied for every frame slot, including the one being predicted. The output is unchanged: the full scene latent, decoded to Gaussians.

The model starts from the trained plain 3DWS and is fine-tuned for 20 epochs on 8-step rollouts of its own predictions (about 80 minutes on one GPU).

### 4.4 Shadow head

The voxel grid stops at the workspace box, so shadows used to be cut off at its edge. The shadow head stacks the latent's 40 height slices into channels, pads to twice the box's side (1.18 m), and runs a small 2D U-Net (3.9 M parameters) to a 256 x 256 map of how much light each table cell loses. The table is drawn as

    lit_table * (1 - s) + dark_table * s

with the two table images taken with the light on and off. Training targets come from the simulator state: the robot meshes and the cloth are projected from the light onto the table. The head is trained on the latents of real frames and, at test time, reads the latents the dynamics model predicts.

## 5. Results

### 5.1 Protocol

Each model sees the first four frames of a held-out episode, then only actions for 196 steps (19.6 s). All 20 held-out episodes are scored.

- **Cloth shape error**: mean distance from the predicted cloth surface to the true surface.
- **Per-particle error**: mean distance of each particle from its true position (particle methods only).
- **PSNR / LPIPS**: rendered views against the simulator's images, over the pixels the world model covers.
- **PSNR beside cloth**: PSNR on a 25-pixel band of table around the cloth, where its shadow falls.

### 5.2 Main comparison

| Method | Cloth shape error | at 20 s | Per-particle error | PSNR | PSNR beside cloth | LPIPS |
|---|---|---|---|---|---|---|
| Spring-mass (XPBD) particles | 2.2 mm | 3.1 mm | 11.6 mm | 21.3 dB | 21.5 dB | 0.082 |
| PGRD-style particles | 2.4 mm | 3.5 mm | 7.6 mm | 21.4 dB | 21.5 dB | 0.080 |
| Learned-only particles | 5.5 mm | 9.9 mm | 29.2 mm | 19.4 dB | 18.4 dB | 0.138 |
| Plain 3DWS | 7.7 mm | 11.0 mm | n/a | 17.6 dB | 18.9 dB | 0.155 |
| **Ours: 3DWS + physics prior + gripper hint** | **5.8 mm** | **7.8 mm** | n/a | **21.4 dB** | **22.7 dB** | **0.122** |
| *Reference: autoencoder on true frames* | *4.0 mm* | *4.0 mm* | n/a | *27.9 dB* | *31.7 dB* | *0.076* |
| *Reference: ours with a perfect prior* | *4.0 mm* | *4.0 mm* | n/a | *23.4 dB* | *27.9 dB* | *0.103* |

Bold marks the better of the two world models.

- **Against plain 3DWS**, our method is better on every metric. Cloth drift at the end of the rollout drops from 11.0 to 7.8 mm.
- **Physics helps particles too.** The PGRD-style correction lowers the solver's per-particle error from 11.6 to 7.6 mm, and removing the solver altogether raises it to 29 mm.
- **Against particle methods**, ours matches their PSNR while predicting the arms itself, but it is behind on cloth shape and LPIPS. The two families are not compared like for like on images: particle methods are handed the true robot and keep a sharp first-frame texture, while a world model predicts the arms and passes everything through an autoencoder whose own limit is 4.0 mm and 27.9 dB.
- **The two reference rows** show where the remaining error sits. With a perfect prior the cloth reaches the autoencoder's limit, so a better prior would translate directly into a better cloth.

### 5.3 Shadows

Four held-out episodes, whole 640 x 480 frames.

| Latents given to the shadow head | Shadow-map overlap with truth (IoU) | Whole-frame PSNR without / with head | Table outside the box, without / with head |
|---|---|---|---|
| True frames | 0.99 | 18.5 / 20.1 dB | 26.3 / 33.4 dB |
| Plain 3DWS rollout | 0.88 | 16.8 / 17.8 dB | 24.6 / 28.2 dB |
| Our rollout | 0.93 | 17.5 / 18.8 dB | 25.8 / 31.6 dB |

- From true latents the head is nearly exact, so the latent contains enough to infer shadows of arm parts that lie outside the workspace box.
- On rollouts, shadows follow the world model's own prediction of the arms. Because our method's arms drift less, its shadows are also more accurate.
- Whole-frame PSNR is low even in the first row because the arm bases outside the workspace box are never drawn.

### 5.4 Videos

In `sim_distill/hybrid/videos/` (held-out episodes 183, 189, 195, 198; two cameras; 20 s):

- `best_ep*.mp4`: simulator, plain 3DWS, ours, PGRD-style particles, spring-mass particles.
- `all_ep*.mp4`: the same plus intermediate variants and learned-only particles.
- `shadow_ep*.mp4`: with and without the shadow head.

## 6. Limitations

- **Scale of the evidence.** One simulated task, 20 held-out episodes, one training run per method. Differences under about 1 dB or 0.5 mm are within run-to-run variation.
- **Cloth accuracy.** Our method tracks the cloth less accurately than the prior that feeds it. The voxel autoencoder limits every world model to 4.0 mm, and the world model does not follow the hint completely.
- **PGRD.** Our reimplementation, on perfect simulated tracks. Its correction network was trained on the same 180 episodes that the hybrid trains on, so the prior is more accurate there (5.5 mm) than on held-out episodes (7.5 mm).
- **Open loop.** The solver never sees the world model's prediction, so the two can drift apart.
- **Shadow head.** Its training targets use the simulator's known light and geometry. On real data they would have to be estimated from camera images. It is a separate network on the latent; the world model's grid itself is not enlarged.
- **No self-contact** in the cloth solver, and the particle renderings look wrong where the cloth folds onto itself.

## 7. Future work

1. Close the loop: read the cloth back out of each predicted latent and correct the solver, so prior and world model stay consistent.
2. Several seeds per method, and more tasks.
3. Train the hybrid from scratch rather than fine-tuning.
4. Shadow targets from real images (ratio of the frame to an empty-table image), to move the method to real data.

## 8. Code

| Location | Contents |
|---|---|
| repository root | mass-spring, XPBD, fused Metal kernels, first PGRD version, benchmarks (`cloth_sim.py`, `torch_sim.py`, `metal_sim.py`, `pgrd.py`, `benchmark.py`) |
| `hybrid/particle_sim.py`, `calibrate.py` | XPBD cloth prior and its parameter fit |
| `hybrid/particles.py` | spring-mass, PGRD-style and learned-only particle models |
| `hybrid/raster.py`, `model.py`, `train.py` | hint channels, hybrid dynamics, training |
| `hybrid/shadow_gt.py`, `shadow_head.py` | shadow targets and shadow head |
| `hybrid/evaluate.py`, `evaluate_particles.py`, `shadow_eval.py`, `make_videos.py` | scoring and videos |
| `hybrid/REPORT.md` | longer technical notes, including ablations |

## References

- Patel, Zhang, Pokkali, Lazebnik, Li. *Physics-Guided Residual Dynamics.* arXiv:2607.13451.
- 3D World Simulator. https://3dworldsimulator.github.io
- Macklin, Müller, Chentanez. *XPBD: Position-Based Simulation of Compliant Constrained Dynamics.* 2016.
- Todorov, Erez, Tassa. *MuJoCo: A physics engine for model-based control.* 2012.
- Kerbl, Kopanas, Leimkühler, Drettakis. *3D Gaussian Splatting for Real-Time Radiance Field Rendering.* 2023.

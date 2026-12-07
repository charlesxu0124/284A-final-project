# Physics-hinted 3D World Simulator: write-up

Status: 2026-12-06. One run per row, one simulated task.

## Summary

We add two things to the 3D World Simulator (3DWS), a learned world model that predicts a voxel latent of the whole scene and decodes it to 3D Gaussians:

1. **A physics hint.** A cheap cloth solver runs beside the world model on the same robot actions. Its cloth is painted into the world model's voxel grid as extra input channels. The world model still predicts the whole scene.
2. **A shadow head.** A small network reads the predicted latent and outputs the table's shadow map over an area larger than the world model's workspace box.

What we found on a two-arm cloth-folding task in simulation (20 held-out episodes, 20 s open-loop rollouts):

- The hint reduces cloth drift. Cloth shape error falls from 7.7 mm (plain 3DWS) to 6.8 mm with a spring-mass hint and 5.7 mm with a PGRD-style hint. With a perfect hint it reaches 4.0 mm, the autoencoder's own floor.
- Hinting the gripper positions as well gives the largest image gain: PSNR rises from 17.6 dB to 21.2 dB, level with the particle baselines. The best model combines the PGRD-style cloth hint with the gripper hint: 5.8 mm and 21.4 dB.
- The particle baselines (spring-mass, and our PGRD-style reimplementation) still track the cloth more accurately (2.2-2.4 mm). They are handed the true robot at every frame and draw no shadows.
- The shadow head recovers the true shadow map almost exactly from true latents (overlap 0.99) and extends the arms' shadows past the workspace box. On rollouts the overlap is 0.88.

The honest one-line reading: the hybrid is a better world model than plain 3DWS and renders things particles cannot (arms, shadows), but it does not beat particle methods at tracking the cloth.

## Setup

- **Task and data.** Two YAM arms fold a 0.30 m cloth (25 x 25 MuJoCo flex) on a table. 200 episodes of 200 frames at 10 Hz; 180 train, 20 held out. One light casts shadows. Four fixed cameras.
- **3DWS.** A sparse 3D autoencoder turns each frame into an 8-channel latent on a 64 x 64 x 40 grid over a 0.59 m workspace box. A 3D U-Net predicts the next latent from four past latents and the action (14 numbers: per arm, commanded position and gripper closed flag). The base model was trained for 80 epochs.
- **Fine-tune protocol.** Every world-model row below starts from that base model and trains 20 more epochs on 8-step rollouts of its own predictions. "Plain 3DWS" gets the same 20 epochs with no hint, so the comparison is fair.
- **Evaluation.** The model sees four true frames, then only actions (and the hint) for 196 steps.

## Method

### 1. Cloth prior

A 25 x 25 particle sheet solved with XPBD: stretch, shear and bend constraints, gravity, a table plane with friction, no self-contact. The gripper position is a lag filter of the commanded position; when a gripper closes, the nearest particle within a radius is pinned to it. Six parameters (shear and bend compliance, damping, friction, lag, attach radius) were fitted to the training episodes by random search. On held-out episodes its particles are 11.4 mm from the truth on average and 22 mm at 20 s.

The stronger prior is PGRD-style: the same solver plus a small network that corrects each particle's velocity every step, trained on multi-step rollouts (7.5 mm on held-out episodes).

### 2. Hint channels

Each frame, the prior's sheet is upsampled and splatted into the world model's grid:

| Channels | Meaning |
|---|---|
| occupancy (1) | how much cloth is in the cell |
| velocity (3) | how the cloth in the cell moves |
| material coordinates (2 + 4 Fourier) | which part of the cloth is in the cell |
| gripper blobs (4, optional) | where each gripper is (lag-filtered command) and whether it is closed |

### 3. Hybrid dynamics

The 3DWS U-Net plus two new convolutions that read the hint channels, one into the first block and one onto the latent. Both start at zero, so at the start of fine-tuning the hybrid is exactly the plain model. The hint is given for every frame slot, including the one being predicted. The output is unchanged: the full scene latent.

The solver runs open loop from the first frame. The world model's predictions are not fed back into it.

### 4. Shadow head

The world model's grid stops at the workspace box, so arm shadows were cut off at its edge. The head takes the latent, stacks its 40 height slices into channels, pads to twice the box's side (1.18 m) and runs a small 2D U-Net (3.9 M parameters) to a 256 x 256 map of how much light each table cell loses. The table is drawn as

    lit_table * (1 - s) + dark_table * s

where the two tables are the empty table with the light on and off. Training targets are computed from the simulator state by projecting the robot meshes and the cloth from the light onto the table. The head is trained on true latents (33 minutes) and applied to predicted latents.

## Baselines

- **Plain 3DWS**: same extra training, no hint.
- **Spring-mass particles**: the cloth prior alone.
- **PGRD-style particles**: solver plus learned correction. This is our reimplementation on perfect simulated tracks, not the authors' code, and its training had not fully converged (validation error still moved between 7.5 and 12.7 mm in the last passes).
- **Learned-only particles**: the correction network with no solver constraints, only inertia.

Particle methods are drawn the way PGRD draws: the first frame's cloth Gaussians ride on the particles with fixed colour, the true robot is given at every frame, over an empty-table image.

## Results

### Main comparison

Cloth shape error is the distance from the predicted cloth surface to the true one. PSNR and LPIPS compare rendered views with the simulator's images over the pixels the world model covers.

| Method | Cloth shape error | at 20 s | Per-particle error | PSNR | PSNR beside cloth | LPIPS |
|---|---|---|---|---|---|---|
| Autoencoder on true frames (ceiling for world models) | 4.0 mm | 4.0 mm | n/a | 27.9 dB | 31.7 dB | 0.076 |
| Plain 3DWS | 7.7 mm | 11.0 mm | n/a | 17.6 dB | 18.9 dB | 0.155 |
| 3DWS + spring-mass cloth hint | 6.8 mm | 9.6 mm | n/a | 18.1 dB | 19.8 dB | 0.151 |
| 3DWS + PGRD-style cloth hint | 5.7 mm | 7.7 mm | n/a | 18.5 dB | 20.4 dB | 0.143 |
| 3DWS + spring-mass cloth hint + gripper hint | 6.5 mm | 9.0 mm | n/a | 21.2 dB | 22.1 dB | 0.123 |
| 3DWS + PGRD-style cloth hint + gripper hint | 5.8 mm | 7.8 mm | n/a | 21.4 dB | 22.7 dB | 0.122 |
| 3DWS + perfect cloth hint (upper bound) | 4.0 mm | 4.0 mm | n/a | 19.8 dB | 23.5 dB | 0.125 |
| 3DWS + perfect cloth and gripper hint (upper bound) | 4.0 mm | 4.0 mm | n/a | 23.4 dB | 27.9 dB | 0.103 |
| Spring-mass particles | 2.2 mm | 3.1 mm | 11.6 mm | 21.3 dB | 21.5 dB | 0.082 |
| PGRD-style particles | 2.4 mm | 3.5 mm | 7.6 mm | 21.4 dB | 21.5 dB | 0.080 |
| Learned-only particles | 5.5 mm | 9.9 mm | 29.2 mm | 19.4 dB | 18.4 dB | 0.138 |

How to read it:

- **Hint versus no hint.** Every hinted model beats plain 3DWS on every column.
- **Cloth.** A better cloth hint gives a better cloth: 11.4 mm, 7.5 mm and 0 mm of hint error give 6.8, 5.7 and 4.0 mm of shape error. The hybrid does not fully follow its hint: the spring-mass solver alone is at 2.2 mm.
- **Arms.** Most of the world model's image error came from the arms drifting, not the cloth. Telling the model where the grippers are adds about 3 dB.
- **World models versus particles on images.** Not a like-for-like comparison. Particle rows are given the true robot and keep a sharp first-frame cloth texture; world-model rows predict the arms and pass everything through an autoencoder whose own ceiling is 27.9 dB.
- **Physics matters for particles.** Without the solver, the learned-only particle model is far worse (29 mm per particle).

### Hint ablations (spring-mass hint)

| Variant | Hint error | Cloth shape error | PSNR |
|---|---|---|---|
| All cloth channels | 11.4 mm | 6.8 mm | 18.1 dB |
| Occupancy and velocity only | 11.4 mm | 6.7 mm | 18.4 dB |
| Untuned solver parameters | 13.6 mm | 6.5 mm | 19.4 dB |
| Coarse 7 x 7 solver | 41.5 mm | 6.9 mm | 18.3 dB |

With the PGRD-style hint, occupancy and velocity only gives 5.8 mm and 19.2 dB (all channels: 5.7 mm, 18.5 dB).

These rows differ by less than we can resolve with one run each. The untuned solver scoring higher than the tuned one is a sign that run-to-run variation is around 1 dB. Two things do seem safe to say: the "which part of the cloth" channels are not needed, and among spring-mass variants the hint's accuracy barely matters, while the step to the PGRD-style hint and to the perfect hint does.

### Shadow head

Four held-out episodes, whole 640 x 480 frames against the simulator.

| Latents given to the head | Shadow-map overlap (IoU) | Whole-frame PSNR, plain table | with shadow head | Table outside the box, plain | with shadow head |
|---|---|---|---|---|---|
| True frames | 0.99 | 18.5 dB | 20.1 dB | 26.3 dB | 33.4 dB |
| Plain 3DWS rollout | 0.88 | 16.8 dB | 17.8 dB | 24.6 dB | 28.2 dB |
| 3DWS + spring-mass hint rollout | 0.88 | 16.9 dB | 17.9 dB | 24.6 dB | 27.7 dB |
| 3DWS + PGRD-style hint rollout | 0.89 | 17.0 dB | 18.0 dB | 24.5 dB | 27.5 dB |
| 3DWS + spring-mass and gripper hint rollout | 0.91 | 17.3 dB | 18.5 dB | 26.0 dB | 31.9 dB |
| 3DWS + PGRD-style and gripper hint rollout | 0.93 | 17.5 dB | 18.8 dB | 25.8 dB | 31.6 dB |

- From true latents the head is nearly exact, so the latent holds enough to infer shadows of arm parts that lie outside the box.
- On rollouts the shadows move with the world model's own arm and cloth drift. The gripper hint reduces that drift, and the shadows outside the box improve with it (overlap there 0.98, against 0.92-0.95 without).
- Whole-frame scores are low even at the ceiling because the arm bases outside the box are never drawn.
- Letting the head shade the whole table, and leaving out the world model's own table layer, removes the rectangular seam at the box edge.

## Videos

Held-out episodes 183, 189, 195, 198; two cameras; 20 s. Files are in `sim_distill/hybrid/videos/`.

| Files | Panels |
|---|---|
| `all_ep*.mp4` | simulator, plain 3DWS, + solver cloth hint, + PGRD cloth hint, + solver and gripper hint, PGRD-style particles, spring-mass particles, learned-only particles |
| `final_ep*.mp4` | simulator, plain 3DWS, + solver hint, + PGRD hint, PGRD-style particles, spring-mass particles |
| `shadow_ep*.mp4` | shows the effect of the shadow head: the hybrid without it and with it (outside the box only) |
| `first_ep*.mp4` | simulator, plain 3DWS, perfect cloth hint |
| `best_ep*.mp4` | simulator, plain 3DWS, 3DWS + PGRD cloth and gripper hint, PGRD-style particles, spring-mass particles |

World-model panels in `all`, `final` and `best` use the shadow head over the whole table. Particle panels have no shadows.

## Limitations

- **Scope.** One simulated task, 20 held-out episodes, one training run per row. Differences under about 1 dB or 0.5 mm should not be trusted.
- **PGRD.** Our reimplementation on perfect simulated tracks, not the authors' code; not fully converged.
- **PGRD-style hint.** Its correction network was trained on the same 180 episodes, so the hint is more accurate there (5.5 mm) than on held-out episodes (7.5 mm).
- **Cloth accuracy.** The hybrid is worse than the solver that feeds it. The autoencoder floor (4.0 mm) caps every world model here.
- **Shadow head.** Targets use the simulator's known light and geometry. On real data they would have to come from camera images. The head is a separate network on top of the latent; the world model's own grid is not enlarged.
- **Rendering.** Particle panels look garbled where the cloth folds over itself. World-model panels with the whole-table shadow have a thin pale fringe around the cloth. Neither is fixed.
- **Novelty.** Conditioning a learned model on a physics prior is the principle behind PGRD and earlier work. What differs here is the form (a hint to a whole-scene latent model, plus a shadow head). No literature check has been done.

## Next steps

1. Close the loop: read the cloth back out of the world model's prediction and correct the solver every step, so the two cannot drift apart.
2. Repeat the main rows with several seeds.
3. Train the hybrid from scratch instead of fine-tuning.
4. A real-data version of the shadow head, with targets from image ratios.

## Code map

All in `hybrid/` (uncommitted).

| File | Purpose |
|---|---|
| `particle_sim.py`, `calibrate.py` | cloth solver and its parameter fit |
| `make_prior.py`, `make_prior_pgrd.py` | prior rollouts for every episode |
| `raster.py` | particles to voxel hint channels |
| `model.py`, `data.py`, `train.py` | hybrid dynamics and training |
| `evaluate.py` | rollout scoring |
| `particles.py`, `particle_render.py`, `evaluate_particles.py` | particle baselines |
| `shadow_gt.py`, `shadow_head.py`, `shadow_eval.py` | shadow targets, head, scoring |
| `make_videos.py` | side-by-side videos |
| `queue3.sh`, `queue4.sh` | the experiment queues (one GPU job at a time) |

Work directory: `sim_distill/hybrid/` (`prior/`, `runs/`, `eval/`, `particles/`, `shadow/`, `shadow_head/`, `videos/`, `logs/`).

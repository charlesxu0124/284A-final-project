# Hybrid: a physics-guided 3D world model for cloth folding

The second phase of the project: the 3D World Simulator (a learned 3D world model) guided by a cheap cloth simulation,
with a head that predicts the table's shadows, compared against particle baselines on simulated two-arm folds.

- [FINAL_REPORT.md](FINAL_REPORT.md): the report (contributions, baselines, method, results).
- [REPORT.md](REPORT.md): longer technical notes with the ablations and a map of every script.

The scripts expect the 3D World Simulator code (`WS_ROOT`) and the simulated fold dataset; the paths at the top of each
script point at the machine the experiments ran on. `queue*.sh`, `shadow_queue.sh` and `long_queue.sh` list the commands of
every experiment in the order they ran.

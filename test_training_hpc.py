"""Testes da lógica do training_hpc.py. Rode: python test_training_hpc.py"""

from training_hpc import (COMPARABLE_FIELDS, add_speedup, batch_per_process,
                          read_launcher, scaled_lr)

SLURM = {"SLURM_PROCID": "5", "SLURM_NTASKS": "8", "SLURM_LOCALID": "1"}
assert read_launcher({**SLURM, "SLURM_STEP_NUM_TASKS": "8"}) == (5, 8, 1)
assert read_launcher(SLURM) == (0, 1, 0)   # no sbatch, fora do srun
assert read_launcher({"RANK": "3", "WORLD_SIZE": "4", "LOCAL_RANK": "1"}) == (3, 4, 1)

assert batch_per_process(64, "global", 16) == 4
assert batch_per_process(64, "processo", 16) == 64
try:
    batch_per_process(64, "global", 3)
except SystemExit:
    pass
else:
    raise AssertionError("64 não é divisível por 3")

assert scaled_lr(64, "linear") == scaled_lr(1024, "none") == 0.001
assert scaled_lr(256, "sqrt") == 0.002
assert scaled_lr(256, "linear") == 0.004


def run(seconds, workers, cpus, gpus=0, seed=42):
    return {**dict.fromkeys(COMPARABLE_FIELDS), "gpu": gpus > 0, "seed": seed,
            "tempo_total_segundos": seconds, "workers": workers, "cpus": cpus,
            "gpus_total": gpus}


runs = [run(25, 8, 8), run(100, 1, 1), run(10, 1, 4, gpus=1),
        run(5, 4, 16, gpus=4), run(50, 1, 1, seed=43)]
add_speedup(runs)
assert [(r["speedup"], r["eficiencia"]) for r in runs] == [
    (4, 0.5), (1, 1), (1, 1), (2, 0.5), (1, 1)]
print("ok")

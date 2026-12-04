import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("benchmarks/results/sweep_t4.csv")))
n = [int(r["vehicles"]) for r in rows]
steps = [int(r["steps"]) for r in rows]
cpu = [float(r["cpu_ms"]) for r in rows]
gpu = [float(r["gpu_compute_ms"]) for r in rows]
e2e = [g + float(r["upload_ms"]) + float(r["download_ms"]) for g, r in zip(gpu, rows)]

sp_compute = [c / g for c, g in zip(cpu, gpu)]
sp_e2e = [c / e for c, e in zip(cpu, e2e)]
work = [a * b for a, b in zip(n, steps)]  # vehicle-updates

os.makedirs("benchmarks/plots", exist_ok=True)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))

ax[0].loglog(n, [w / t for w, t in zip(work, cpu)], "o-", label="CPU (1 thread)")
ax[0].loglog(n, [w / t for w, t in zip(work, gpu)], "s-", label="GPU compute only")
ax[0].set_xlabel("vehicles"); ax[0].set_ylabel("vehicle-updates per ms")
ax[0].set_title("Throughput"); ax[0].legend(); ax[0].grid(True, which="both", alpha=0.3)

ax[1].semilogx(n, sp_compute, "s-", label="compute only")
ax[1].semilogx(n, sp_e2e, "o-", label="end-to-end (upload + compute + download)")
ax[1].axhline(1.0, color="gray", linestyle="--", label="CPU = GPU")
ax[1].set_xlabel("vehicles"); ax[1].set_ylabel("speedup over CPU (x)")
ax[1].set_title("Tesla T4 vs single-threaded CPU"); ax[1].legend(); ax[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("benchmarks/plots/speedup.png", dpi=150)

print(f"{'vehicles':>9} {'steps':>6} {'compute x':>10} {'end-to-end x':>13}")
for a, s, c, e in zip(n, steps, sp_compute, sp_e2e):
    print(f"{a:>9} {s:>6} {c:>10.2f} {e:>13.2f}")
first = next((a for a, e in zip(n, sp_e2e) if e > 1.0), None)
print("GPU wins end-to-end from:", first if first else "never in this range")
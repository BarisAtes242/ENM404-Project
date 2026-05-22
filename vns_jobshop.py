"""
ENM404 - Production Scheduling Project
Group 14: Job-Shop Scheduling with Variable Neighbourhood Search (VNS)

Benchmark Instances (Group 11-14):
  - FT10  : Fisher & Thompson 10x10  (Easy)      BKS = 930
            Kaynak: Fisher & Thompson (1963), Industrial Scheduling, Prentice Hall.
            Dogrulama: OR-Library (Beasley, 1990).

  - FT20  : Fisher & Thompson 20x5   (Moderate)  BKS = 1165
            Kaynak: Fisher & Thompson (1963), ayni kaynak.
            Dogrulama: OR-Library (Beasley, 1990).

  - LA26  : Lawrence 20x10           (Hard)       BKS = 1218
            Kaynak: Lawrence, S. (1984). Resource Constrained Project Scheduling.
            GSIA, Carnegie Mellon University.
            Dogrulama: Nowicki & Smutnicki (1996), Management Science, 42(6), 797-813.

  - LA40  : Lawrence 15x15           (Hard)       BKS = 1222
            Kaynak: Lawrence, S. (1984), ayni kaynak.
            Dogrulama: Nowicki & Smutnicki (1996), ayni kaynak.

  - ORB02 : Applegate & Cook 10x10   (Hard)       BKS = 899
            Kaynak: Applegate, D. & Cook, W. (1991). A Computational Study of the
            Job-Shop Scheduling Problem. ORSA Journal on Computing, 3(2), 149-156.
"""

import os
import random
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict

# ─────────────────────────────────────────────
# 1. PROBLEM TANIMI
# ─────────────────────────────────────────────

class JobShopInstance:
    """
    JSSP Ornegi.
    Amac: C_max = max_j { C_j } minimize et
    Kisitlar:
      - Precedence: her operasyon bir onceki bitmeden baslayamaz
      - Disjunctive: bir makine ayni anda tek is isler
      - Non-negativity: s_{j,k} >= 0
    """
    def __init__(self, name, n_jobs, n_machines, processing_times, machine_sequences):
        self.name = name
        self.n_jobs = n_jobs
        self.n_machines = n_machines
        self.processing_times = processing_times
        self.machine_sequences = machine_sequences

    def __repr__(self):
        return f"JSSP({self.name}: {self.n_jobs}x{self.n_machines})"


# ─────────────────────────────────────────────
# 2. TXT DOSYASINDAN YUKLE
# ─────────────────────────────────────────────

def load_from_file(filepath, name=None):
    """OR-Library formatindaki txt dosyasini yukle."""
    with open(filepath) as f:
        lines = [l.strip() for l in f if l.strip()]
    n_jobs, n_machines = map(int, lines[0].split())
    processing_times = []
    machine_sequences = []
    for i in range(1, n_jobs + 1):
        nums = list(map(int, lines[i].split()))
        machines = nums[0::2]
        times    = nums[1::2]
        machine_sequences.append(machines)
        processing_times.append(times)
    instance_name = name or os.path.basename(filepath).replace(".txt", "").upper()
    return JobShopInstance(instance_name, n_jobs, n_machines, processing_times, machine_sequences)


# ─────────────────────────────────────────────
# 3. COZUM TEMSILI & DEGERLENDIRME
# ─────────────────────────────────────────────

def decode_solution(instance, permutation):
    job_op_count     = [0] * instance.n_jobs
    job_end_time     = [0] * instance.n_jobs
    machine_end_time = [0] * instance.n_machines
    schedule = defaultdict(list)

    for job_id in permutation:
        op_idx = job_op_count[job_id]
        if op_idx >= instance.n_machines:
            continue
        machine   = instance.machine_sequences[job_id][op_idx]
        proc_time = instance.processing_times[job_id][op_idx]
        start = max(job_end_time[job_id], machine_end_time[machine])
        end   = start + proc_time
        job_end_time[job_id]      = end
        machine_end_time[machine] = end
        schedule[machine].append((job_id, op_idx, start, end))
        job_op_count[job_id] += 1

    return max(machine_end_time), schedule


def random_permutation(instance):
    perm = []
    for j in range(instance.n_jobs):
        perm.extend([j] * instance.n_machines)
    random.shuffle(perm)
    return perm


# ─────────────────────────────────────────────
# 4. KOMŞULUK YAPILARI
# ─────────────────────────────────────────────

def neighbourhood_swap(perm):
    """N1: Iki rastgele pozisyonu swap et."""
    nb = perm[:]
    i, j = random.sample(range(len(perm)), 2)
    nb[i], nb[j] = nb[j], nb[i]
    return nb

def neighbourhood_insert(perm):
    """N2: Bir elemani sil, baska yere ekle."""
    nb = perm[:]
    i = random.randint(0, len(perm) - 1)
    j = random.randint(0, len(perm) - 1)
    while i == j:
        j = random.randint(0, len(perm) - 1)
    elem = nb.pop(i)
    nb.insert(j, elem)
    return nb

def neighbourhood_block_move(perm):
    """N3: 2-4 elemanlik blok baska yere tasindi."""
    nb = perm[:]
    n = len(perm)
    block_size = random.randint(2, min(4, n // 2))
    i = random.randint(0, n - block_size)
    j = random.randint(0, n - block_size)
    while abs(i - j) < block_size:
        j = random.randint(0, n - block_size)
    block = nb[i:i + block_size]
    del nb[i:i + block_size]
    insert_pos = j if j < i else j - block_size
    insert_pos = max(0, min(insert_pos, len(nb)))
    for k, elem in enumerate(block):
        nb.insert(insert_pos + k, elem)
    return nb

NEIGHBOURHOODS = [neighbourhood_swap, neighbourhood_insert, neighbourhood_block_move]


# ─────────────────────────────────────────────
# 5. VNS ALGORİTMASI
# ─────────────────────────────────────────────

def local_search(instance, solution, max_iter=200):
    """First-improvement local search — N1 (swap)."""
    current = solution[:]
    current_ms, _ = decode_solution(instance, current)
    for _ in range(max_iter):
        nb = neighbourhood_swap(current)
        nb_ms, _ = decode_solution(instance, nb)
        if nb_ms < current_ms:
            current, current_ms = nb, nb_ms
    return current, current_ms


def vns(instance, max_time=30, max_no_improve=500, seed=None):
    """
    Variable Neighbourhood Search (VNS).
    1. Baslangic: rastgele cozum + local search (300 iter)
    2. Shaking: k. komsulukta rastgele cozum
    3. Local search (100 iter)
    4. Kabul: iyilesme varsa k=0, yoksa k++
    5. Dur: sure limiti veya max_no_improve
    """
    if seed is not None:
        random.seed(seed)

    current, current_ms = local_search(
        instance, random_permutation(instance), max_iter=300
    )
    best, best_ms = current[:], current_ms
    history = [best_ms]
    no_improve = 0
    k = 0
    start_time = time.time()

    while time.time() - start_time < max_time and no_improve < max_no_improve:
        shaken = NEIGHBOURHOODS[k % 3](current)
        improved, improved_ms = local_search(instance, shaken, max_iter=100)

        if improved_ms < current_ms:
            current, current_ms = improved[:], improved_ms
            k, no_improve = 0, 0
            if current_ms < best_ms:
                best, best_ms = current[:], current_ms
        else:
            k = (k + 1) % 3
            no_improve += 1

        history.append(best_ms)

    return best, best_ms, history, time.time() - start_time


# ─────────────────────────────────────────────
# 6. DENEYSEL ANALIZ
# ─────────────────────────────────────────────

def run_experiment(instance, n_runs=10, max_time=20, verbose=True):
    results, histories, times = [], [], []

    if verbose:
        print(f"\n{'='*55}")
        print(f"  Instance: {instance.name} | Runs: {n_runs}")
        print(f"{'='*55}")

    for run in range(n_runs):
        _, ms, hist, elapsed = vns(instance, max_time=max_time, seed=run * 17)
        results.append(ms)
        histories.append(hist)
        times.append(elapsed)
        if verbose:
            print(f"  Run {run+1:2d}: Makespan = {ms:6d}  |  Time = {elapsed:.1f}s")

    stats = {
        "instance"   : instance.name,
        "best"       : min(results),
        "worst"      : max(results),
        "mean"       : np.mean(results),
        "std"        : np.std(results),
        "avg_time"   : np.mean(times),
        "all_results": results,
        "histories"  : histories,
    }

    if verbose:
        print(f"\n  Best    : {stats['best']}")
        print(f"  Worst   : {stats['worst']}")
        print(f"  Mean    : {stats['mean']:.1f}")
        print(f"  Std Dev : {stats['std']:.2f}")
        print(f"  Avg Time: {stats['avg_time']:.1f}s")

    return stats


# ─────────────────────────────────────────────
# 7. GORSELLEŞTİRME
# ─────────────────────────────────────────────

def plot_convergence(all_stats, save_path="convergence.png"):
    n = len(all_stats)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    for ax, stats in zip(axes, all_stats):
        for i, hist in enumerate(stats["histories"]):
            ax.plot(hist, alpha=0.45, linewidth=0.8, color=colors[i % len(colors)])
        best_idx = stats["all_results"].index(stats["best"])
        ax.plot(stats["histories"][best_idx], linewidth=2.0, color="black",
                label=f"Best: {stats['best']}")
        ax.set_title(stats["instance"], fontsize=10, fontweight="bold")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Makespan")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle("VNS Convergence Curves – Group 14", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Kaydedildi] {save_path}")


def plot_gantt(instance, solution, makespan, save_path="gantt.png"):
    _, schedule = decode_solution(instance, solution)
    colors = plt.cm.Set3(np.linspace(0, 1, instance.n_jobs))
    fig, ax = plt.subplots(figsize=(14, max(4, instance.n_machines * 0.7)))

    for machine_id in range(instance.n_machines):
        for (job_id, op_idx, start, end) in schedule.get(machine_id, []):
            ax.barh(machine_id, end - start, left=start,
                    color=colors[job_id], edgecolor="black", linewidth=0.4, alpha=0.85)
            if (end - start) > makespan * 0.02:
                ax.text((start + end) / 2, machine_id, f"J{job_id+1}",
                        ha="center", va="center", fontsize=6, fontweight="bold")

    ax.set_yticks(range(instance.n_machines))
    ax.set_yticklabels([f"M{i+1}" for i in range(instance.n_machines)])
    ax.set_xlabel("Time")
    ax.set_title(f"Gantt Chart – {instance.name} | Makespan: {makespan}", fontweight="bold")
    ax.axvline(x=makespan, color="red", linestyle="--", linewidth=1.5)
    legend_patches = [mpatches.Patch(color=colors[j], label=f"Job {j+1}")
                      for j in range(instance.n_jobs)]
    ax.legend(handles=legend_patches, loc="lower right", fontsize=6,
              ncol=min(6, instance.n_jobs))
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Kaydedildi] {save_path}")


def plot_boxplot(all_stats, save_path="boxplot.png"):
    fig, ax = plt.subplots(figsize=(10, 5))
    data   = [s["all_results"] for s in all_stats]
    labels = [s["instance"]    for s in all_stats]
    ax.boxplot(data, tick_labels=labels, patch_artist=True,
               boxprops=dict(facecolor="#AED6F1"),
               medianprops=dict(color="red", linewidth=2))
    ax.set_title("Makespan Distribution across Runs – Group 14", fontweight="bold")
    ax.set_ylabel("Makespan")
    ax.set_xlabel("Instance")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Kaydedildi] {save_path}")


# ─────────────────────────────────────────────
# 8. ANA PROGRAM
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  ENM404 – Group 14: Job-Shop Scheduling + VNS")
    print("=" * 60)

    instances = [
        ("Easy",     "ft10.txt",  "FT10 (10x10)",  930),
        ("Moderate", "ft20.txt",  "FT20 (20x5)",  1165),
        ("Hard-1",   "la26.txt",  "LA26 (20x10)", 1218),
        ("Hard-2",   "la40.txt",  "LA40 (15x15)", 1222),
        ("Hard-3",   "orb02.txt", "ORB02 (10x10)", 899),
    ]

    all_stats = []

    for difficulty, filename, label, best_known in instances:
        inst = load_from_file(filename, name=label)
        print(f"\n[{difficulty}] {inst}")
        stats = run_experiment(inst, n_runs=10, max_time=20, verbose=True)
        stats["best_known"] = best_known
        gap = (stats["best"] - best_known) / best_known * 100
        print(f"  Optimality Gap: {gap:.2f}%  (Best Known: {best_known})")
        stats["gap"] = gap
        all_stats.append(stats)

    # Gorselleştirme
    print("\n[Gorselleştirme oluşturuluyor...]")
    plot_convergence(all_stats, save_path="convergence.png")
    plot_boxplot(all_stats, save_path="boxplot.png")

    # Gantt – tum instancelar
    gantt_instances = [
        ("ft10.txt",  "FT10 (10x10)", "gantt_ft10.png"),
        ("ft20.txt",  "FT20 (20x5)",  "gantt_ft20.png"),
        ("la26.txt",  "LA26 (20x10)", "gantt_la26.png"),
        ("la40.txt",  "LA40 (15x15)", "gantt_la40.png"),
        ("orb02.txt", "ORB02 (10x10)","gantt_orb02.png"),
    ]
    for fname, label, gpath in gantt_instances:
        inst = load_from_file(fname, name=label)
        sol, ms, _, _ = vns(inst, max_time=20, seed=42)
        plot_gantt(inst, sol, ms, save_path=gpath)

    # Ozet Tablo
    print("\n" + "=" * 80)
    print(f"{'Instance':<18} {'Difficulty':<10} {'Best':>7} {'Mean':>8} "
          f"{'Std':>7} {'Worst':>7} {'BKS':>7} {'Gap%':>7}")
    print("-" * 80)
    difficulties = ["Easy", "Moderate", "Hard-1", "Hard-2", "Hard-3"]
    for s, d in zip(all_stats, difficulties):
        print(f"{s['instance']:<18} {d:<10} {s['best']:>7} {s['mean']:>8.1f} "
              f"{s['std']:>7.2f} {s['worst']:>7} {s['best_known']:>7} {s['gap']:>6.2f}%")
    print("=" * 80)
    print("\nTamamlandi! Dosyalar: convergence.png, boxplot.png, gantt.png")
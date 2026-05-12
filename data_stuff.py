import numpy as np
from pathlib import Path

folder = Path("generation_log")
files = sorted(folder.glob("*.npz"), key=lambda x: x.stat().st_mtime)
load_file = files[-1]

data = np.load(load_file)
if data is None:
    raise FileNotFoundError

best_fitnesses = data['best_fitness']
survivor_fit = data['survivor_fitness']
gen_count = len(best_fitnesses)
gen_num = data["generation"]
survivor_dnas = data['survivor_dna'].flatten().reshape(gen_count, 5, 48)
all_dnas = data["all_dna"].flatten().reshape(gen_count, -1, 48)

fitness_lost_gen = []
for i in range(gen_count-2):
    elite_count = 0
    for survivor in survivor_dnas[i]:
        is_in = True
        for dna in survivor:
            if dna not in all_dnas[i+1]:
                is_in = False
                break
        if is_in:
            elite_count += 1

    for j in range(5):
        if survivor_fit[i][j] > survivor_fit[i+1][j]:
            fitness_lost_gen.append(i+1)
            break

    print(f"survivor fit gen {gen_num[i]}: {survivor_fit[i]}")

print(f"survivor fitness loss gen: {fitness_lost_gen}")
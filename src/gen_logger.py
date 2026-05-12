import numpy as np
import datetime
import os
from pathlib import Path

class GenLogger:
    '''
    class for storing a generation data and storing them in a file
    '''
    log_folder = "generation_log"

    def __init__(self):
        self.history = {
            "generation": [],
            "best_fitness": [],
            "survivor_fitness": [],
            "survivor_dna": [],
            "all_dna": []
        }

    def log_generation(self, gen_num, fitness_scores, survivor_dna, all_dna):
        self.history["generation"].append(gen_num)
        self.history["best_fitness"].append(np.max(fitness_scores))
        sorted_fit = np.sort(fitness_scores)
        self.history["survivor_fitness"].append(sorted_fit[-5:])
        self.history["survivor_dna"].append(np.array(survivor_dna))
        self.history["all_dna"].append(np.array(all_dna))

    def save_to_disk(self):
        folder = Path(self.log_folder)
        if not os.path.isdir(folder):
            folder = Path.cwd()

        # create a unique filename based on the current time
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = folder / f"run_{timestamp}.npz"

        for key, value in self.history.items():
            if key == "survivor_dna" or key == "all_dna":
                self.history[key] = np.vstack(value)
            else:
                self.history[key] = np.array(value)

        for key, value in self.history.items():
            arr = np.array(value)
            if arr.dtype == object:
                print(f"warning: {key} is causing a pickle")
        
        np.savez_compressed(filename, **self.history)
        print(f"Simulation data saved to {filename}")
from src.car_simulation.car_sim import CarSim
from src.renderer import Renderer
from src.ai.god import God
import pygame as pg
import time
import atexit
from pathlib import Path

class NNSimulation:
    def __init__(self):
        pg.init()
        self.screen_width = 1280
        self.screen_height = 720

        self.screen = pg.display.set_mode((self.screen_width, self.screen_height))
        self.clock = pg.time.Clock()

        #load settings
        track = "track-3.png"
        gen_log_folder = Path(__file__).resolve().parent.parent / "generation_log"
        files = sorted(gen_log_folder.glob("*.npz"), key=lambda x: x.stat().st_mtime)
        continue_path = files[-1]

        self.accumulated_time = 0.0
        self.car_sim = CarSim(sim_width=1280, sim_height=720, track_file=track)
        self.renderer = Renderer(self.car_sim, self.screen, self.screen_width, self.screen_height)

        self.god = God(self.car_sim, conitnue_path=continue_path)
        self.FIXED_DT = self.car_sim.FIXED_DT
        self.update_every_loop = False
        self.is_x_down = False

        # performance log
        self.total_time = 0.0
        self.total_update_time = 0.0
        self.total_draw_time = 0.0
        self.logged = False
        self.log_ready = False

        atexit.register(self.god.save_gen_log)

    def update_loop(self):
        self.god.update_sims()

    def run(self):
        start_time = time.perf_counter()
        running = True
        while running:
            dt = time.perf_counter() - start_time
            start_time = time.perf_counter()
            self.total_time += dt

            if self.god.is_over and not self.logged:
                self.log_ready = True

            # poll for events
            # pg.QUIT event means the user clicked X to close your window
            for event in pg.event.get():
                if event.type == pg.QUIT:
                    running = False

            # fill the screen with a color to wipe away anything from last frame
            self.screen.fill("black")

            self.handle_input()

            # main update loop
            start_update_time = time.perf_counter()
            if not self.update_every_loop:
                self.accumulated_time += dt
                while self.accumulated_time >= self.FIXED_DT:
                    self.accumulated_time -= self.FIXED_DT
                    self.update_loop()
            else:
                self.update_loop()
            self.total_update_time += time.perf_counter() - start_update_time

            # draw the sim
            start_draw_time = time.perf_counter()
            self.draw_sim()
            self.total_draw_time += time.perf_counter() - start_draw_time

            if self.god.is_over:
                self.god.new_gen()

            # flip() the display to put your work on screen
            pg.display.flip()

            if self.log_ready:
                self.log_performance()
                self.logged = True
                self.log_ready = False

        pg.quit()

    def handle_input(self):
        keys = pg.key.get_pressed()
        if keys[pg.K_r]:
            self.god.reset_sims()

            self.logged = False
            self.accumulated_time = 0.0

            # reset performance log
            self.total_time = 0.0
            self.total_update_time = 0.0
            self.total_draw_time = 0.0

        if keys[pg.K_SPACE]:
            self.god.new_gen()

            self.logged = False
            self.accumulated_time = 0.0

            # reset performance log
            self.total_time = 0.0
            self.total_update_time = 0.0
            self.total_draw_time = 0.0
        
        if not self.is_x_down:
            if keys[pg.K_x]:
                self.is_x_down = True
                self.update_every_loop = not self.update_every_loop
        else:
            if not keys[pg.K_x]:
                self.is_x_down = False

    def draw_sim(self):
        # draw the track
        self.renderer.draw_track(self.car_sim)

        # draw the cars
        car_sims = self.god.sims
        for sim in car_sims:
            if sim.is_over:
                self.renderer.draw_dead_car(sim.car)
            else:
                self.renderer.draw_car(sim.car)

    def log_performance(self):
        update_perc = (self.total_update_time / self.total_time) * 100 if self.total_time > 0 else 0
        draw_perc = (self.total_draw_time / self.total_time) * 100 if self.total_time > 0 else 0
        print("Performance Log:")
        print(f"Total Time: {self.total_time:.4f}s")
        print(f"Total Update Time: {self.total_update_time:.4f}s || {update_perc:.2f}%")
        print(f"Total Draw Time: {self.total_draw_time:.4f}s || {draw_perc:.2f}%")

        sensor_calc_time = self.god.sensor_calc_time
        nn_decision_time = self.god.do_something_time
        sensor_perc = (sensor_calc_time / self.total_update_time) * 100 if self.total_update_time > 0 else 0
        nn_perc = (nn_decision_time / self.total_update_time) * 100 if self.total_update_time > 0 else 0
        print("AI Computation Breakdown:")
        print(f"Sensor Calculation Time: {sensor_calc_time:.4f}s || {sensor_perc:.2f}% of update time")
        print(f"NN Decision Time: {nn_decision_time:.4f}s || {nn_perc:.2f}% of update time")
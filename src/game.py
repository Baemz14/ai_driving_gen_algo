import pygame as pg
from src.car_simulation.car_sim import CarSim
import time
import numpy as np

# right now im just squashing all game logic into one file for prototyping,
# the main point of this project is the neural network and genetic algorithm to teach it to play this game
class Game:
    def __init__(self):
        pg.init()
        self.screen_width = 1280
        self.screen_height = 720

        self.screen = pg.display.set_mode((self.screen_width, self.screen_height))
        self.clock = pg.time.Clock()

        self.accumulated_time = 0.0
        sim_width = int(1280)
        sim_height = int(720)
        self.car_sim = CarSim(sim_width=sim_width, sim_height=sim_height, track_file="track-1.png")

        # for drawing the car
        car_size = self.car_sim.car.size
        self.car_sprite = create_car_texture(car_size[0], car_size[1])

    def play(self):
        start_time = time.perf_counter()
        running = True
        accumulated_time = 0.0
        while running:
            dt = time.perf_counter() - start_time
            start_time = time.perf_counter()

            # poll for events
            # pg.QUIT event means the user clicked X to close your window
            for event in pg.event.get():
                if event.type == pg.QUIT:
                    running = False

            # fill the screen with a color to wipe away anything from last frame
            self.screen.fill("black")

            # main update
            self.handle_input()
            accumulated_time += dt
            while accumulated_time >= self.car_sim.FIXED_DT:
                accumulated_time -= self.car_sim.FIXED_DT
                self.update_loop()

            # draw the sim
            self.draw_sim()

            # flip() the display to put your work on screen
            pg.display.flip()

            self.clock.tick(60)  # limits FPS to 60

        pg.quit()

    def update_loop(self):
        # Update sim here
        self.car_sim.update()

    def draw_sim(self):
        # draw the track
        track_tex = self.car_sim.track_tex.swapaxes(0, 1)
        grayscale = (track_tex*255).astype(np.uint8)
        color_tex = np.stack([grayscale]*3, axis=-1)  # convert to RGB
        track_texture = pg.surfarray.make_surface(color_tex)
        self.screen.blit(track_texture, (0, 0))

        # draw the car
        x, y = convert_sim_pos_to_screen(
            self.car_sim.car.position,
            self.car_sim.sim_width,
            self.car_sim.sim_height,
            self.screen_width,
            self.screen_height
        )
        angle_degrees = -np.degrees(self.car_sim.car.dir)  # negative for pygame's y-axis direction
        rotated_sprite = pg.transform.rotate(self.car_sprite, angle_degrees)

        rect = rotated_sprite.get_rect(center=(x, y))
        self.screen.blit(rotated_sprite, rect)

        # draw sensor lines for debug
        sensor_points = self.car_sim.car.get_sensor_points()
        sensor_readings = self.car_sim.get_sensor_readings()
        for i, point in enumerate(sensor_points):
            dist = sensor_readings[i]
            direction = point - self.car_sim.car.position
            direction /= np.linalg.norm(direction)
            sensor_end = point + direction * dist

            screen_start_point = convert_sim_pos_to_screen(
                point,
                self.car_sim.sim_width,
                self.car_sim.sim_height,
                self.screen_width,
                self.screen_height
            )
            screen_end_point = convert_sim_pos_to_screen(
                sensor_end,
                self.car_sim.sim_width,
                self.car_sim.sim_height,
                self.screen_width,
                self.screen_height
            )

            pg.draw.line(self.screen, (0, 255, 255), screen_start_point, screen_end_point, 2)
            pg.draw.circle(self.screen, (255, 0, 0), screen_end_point, 5)

    def handle_input(self):
        keys = pg.key.get_pressed()
        if keys[pg.K_a]:
            self.car_sim.steer_left()
        if keys[pg.K_d]:
            self.car_sim.steer_right()
        if keys[pg.K_r]:
            self.car_sim.reset()
        
        mouse_pressed = pg.mouse.get_pressed()
        if mouse_pressed[0]:  # Left mouse button
            mouse_x, mouse_y = pg.mouse.get_pos()
            print(f"({mouse_x}, {mouse_y})")

def create_car_texture(width, height):
    # pygame.SRCALPHA allows for transparency (so the car isn't a black box)
    texture = pg.Surface((width, height), pg.SRCALPHA)
    
    # body We draw relative to the texture, so (0, 0) is the top-left of this sprite
    pg.draw.rect(texture, (200, 50, 50), (0, 0, width, height), border_radius=4)
    
    # Headlights on the right side (Front)
    headlight_w = width // 5
    headlight_h = height // 3
    # Top Light
    pg.draw.rect(texture, (255, 255, 0), (width - headlight_w, 2, headlight_w, headlight_h))
    # Bottom Light
    pg.draw.rect(texture, (255, 255, 0), (width - headlight_w, height - headlight_h - 2, headlight_w, headlight_h))
    
    #Draw a roof/windshield for style
    pg.draw.rect(texture, (20, 20, 20), (width//3, 2, width//3, height-4))

    return texture

def convert_sim_pos_to_screen(sim_pos, sim_width, sim_height, screen_width, screen_height):
    """
    Convert simulation coordinates to screen coordinates.
    
    :param sim_pos: numpy array of shape (2,) representing (x, y) in simulation space
    :param sim_width: width of the simulation area
    :param sim_height: height of the simulation area
    :param screen_width: width of the screen
    :param screen_height: height of the screen
    :return: tuple (screen_x, screen_y)
    """
    screen_x = int((sim_pos[0] / sim_width) * screen_width)
    screen_y = int((sim_pos[1] / sim_height) * screen_height)
    return (screen_x, screen_y)
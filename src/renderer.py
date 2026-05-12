import pygame as pg
import numpy as np

car_sprite = None

class Renderer:
    def __init__(self, car_sim, screen, screen_width, screen_height):
        self.screen = screen
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.sim_width = car_sim.sim_width
        self.sim_height = car_sim.sim_height

        car_size = car_sim.car.size
        self.car_sprite = create_car_texture(car_size[0], car_size[1])
        self.dead_car_sprite = self.car_sprite.copy()
        self.dead_car_sprite.set_alpha(100)  # make it semi-transparent

    def draw_car(self, car):
        x, y = convert_sim_pos_to_screen(
            car.position,
            self.sim_width,
            self.sim_height,
            self.screen_width,
            self.screen_height
        )
        angle_degrees = -np.degrees(car.dir)  # negative for pygame's y-axis direction
        rotated_sprite = pg.transform.rotate(self.car_sprite, angle_degrees)

        rect = rotated_sprite.get_rect(center=(x, y))
        self.screen.blit(rotated_sprite, rect)

    def draw_dead_car(self, car):
        x, y = convert_sim_pos_to_screen(
            car.position,
            self.sim_width,
            self.sim_height,
            self.screen_width,
            self.screen_height
        )
        angle_degrees = -np.degrees(car.dir)  # negative for pygame's y-axis direction
        rotated_sprite = pg.transform.rotate(self.dead_car_sprite, angle_degrees)

        rect = rotated_sprite.get_rect(center=(x, y))
        self.screen.blit(rotated_sprite, rect)

    def draw_track(self, car_sim):
        # draw the track
        track_tex = car_sim.track_tex.swapaxes(0, 1)
        grayscale = (track_tex*255).astype(np.uint8)
        color_tex = np.stack([grayscale]*3, axis=-1)  # convert to RGB

        # coloring breadcrumb
        breadcrumb_mask = track_tex == 2
        color_tex[breadcrumb_mask] = [255, 0, 0]

        track_texture = pg.surfarray.make_surface(color_tex)
        self.screen.blit(track_texture, (0, 0))

    def draw_sensors(self, car, sensor_readings):
        sensor_points = car.get_sensor_points()
        for i, point in enumerate(sensor_points):
            dist = sensor_readings[i]
            direction = point - car.position
            direction /= np.linalg.norm(direction)
            sensor_end = point + direction * dist

            screen_start_point = convert_sim_pos_to_screen(
                point,
                self.sim_width,
                self.sim_height,
                self.screen_width,
                self.screen_height
            )
            screen_end_point = convert_sim_pos_to_screen(
                sensor_end,
                self.sim_width,
                self.sim_height,
                self.screen_width,
                self.screen_height
            )

            pg.draw.line(self.screen, (0, 255, 255), screen_start_point, screen_end_point, 2)
            pg.draw.circle(self.screen, (255, 0, 0), screen_end_point, 5)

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
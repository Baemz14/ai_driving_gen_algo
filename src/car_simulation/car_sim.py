from src.car_simulation.car import Car
import numpy as np
from src.utils.track_loader import load_track

class CarSim:
    def __init__(self, sim_width, sim_height, track_file="track-1.png", *, max_distance=300):
        self.sim_width = sim_width
        self.sim_height = sim_height

        self.FIXED_DT = 1 / 60  # Fixed time step for updates

        self.track_file = track_file
        track_tex, spawn_pos, spawn_angle, car_width, car_height, breadcrumbs = load_track(track_file, sim_width, sim_height)
        self.track_tex = np.array(track_tex).astype(np.uint8)

        speed = 200 * self.FIXED_DT
        self.car = Car(spawn_pos, spawn_angle, speed=speed, size=(car_width, car_height))

        # data for resetting the car
        self.start_pos = np.array(spawn_pos).astype(np.float32)
        self.start_angle = np.float32(spawn_angle)
        self.start_speed = speed

        self.is_over = False

        # steering
        self._steer_buffer = 0
        self.steer_strength = 0.07  # radians per input

        self.max_distance = max_distance  # max sensor distance

        self.update_total = 0 # total number of updates since since creation or last reset

        # breadcrumb collision
        self.breadcrumbs = breadcrumbs
        self.collided_bc = []
        self.bc_collected = 0

    def update(self):
        """
        update the sim for a fixed dt of 1/60 seconds
        """
        if self.is_over:
            return
        self.update_total += 1

        if self._steer_buffer != 0:
            self.car.steer(self.steer_strength * self._steer_buffer)
            self._steer_buffer = 0
        self.car.move()

        if self.collision_check():
            self.is_over = True

        #self.breadcrumbs_collision()

    def collision_check(self):
        """
        check if the car is colliding with the track boundaries
        """
        car_corners = self.car.get_corners()
        for corner in car_corners:
            x, y = corner
            if x < 0 or x >= self.sim_width or y < 0 or y >= self.sim_height:
                return True
            if not self.track_tex[int(y), int(x)]:
                return True
        return False
    
    def breadcrumbs_collision(self):
        """
        check if car collided with a breadcrumb
        """
        for breadcrumb in self.breadcrumbs:
            if breadcrumb in self.collided_bc:
                if not self.is_inside_car(breadcrumb):
                    self.collided_bc.remove(breadcrumb)
                continue

            if self.is_inside_car(breadcrumb):
                self.collided_bc.append(breadcrumb)
                self.bc_collected += 1

    def is_inside_car(self, position):
        """
        checks if a position is inside the car
        
        :param position: position to check
        """
        theta = -self.car.dir # TODO: dont like the name dir, its an angle
        rotate = np.array([
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1]
        ])
        translate = np.array([
            [1, 0, -self.car.position[0]],
            [0, 1, -self.car.position[1]],
            [0, 0, 1]
        ])
        transform = rotate @ translate

        homogen_pos = np.array([position[0], position[1], 1])
        transformed_pos = homogen_pos @ transform.T

        x_axis = abs(transformed_pos[0]) <= abs(self.car.size[0]/2.0)
        y_axis = abs(transformed_pos[1]) <= abs(self.car.size[1]/2.0)

        return x_axis and y_axis
    
    def reset(self):
        """
        reset the car to the starting position
        """
        # For simplicity, just reset speed to initial value
        self.car.speed = self.start_speed
        self.car.position = self.start_pos.copy()
        self.car.dir = self.start_angle
        self.is_over = False
        self.update_total = 0

    def steer_left(self):
        self._steer_buffer = -1
    def steer_right(self):
        self._steer_buffer = 1

    def get_sensor_readings(self):
        """
        Calculate the distance readings for the car's 5 sensors and set the sensor_readings attribute.

        :param max_distance: maximum distance the sensors can read
        :return: numpy array of size 5 with distance readings
        """
        sensor_points = self.car.get_sensor_points()
        readings = np.zeros(5, dtype=np.float32)

        for index, point in enumerate(sensor_points):
            direction = point - self.car.position
            direction /= np.linalg.norm(direction)

            for dist in range(1, self.max_distance + 1):
                check_point = point + direction * dist
                x, y = int(check_point[0]), int(check_point[1])

                if x < 0 or x >= self.sim_width or y < 0 or y >= self.sim_height:
                    readings[index] = dist
                    break
                if not self.track_tex[y, x]:
                    readings[index] = dist
                    break
            else:
                readings[index] = self.max_distance

        return readings
    
    def clone(self):
        """
        Create a clone of the current CarSim instance with the same track and car parameters.

        :return: a new CarSim instance
        """
        return CarSim(self.sim_width, self.sim_height, track_file=self.track_file)
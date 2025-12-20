import numpy as np

class Car:
    def __init__(self, position, angle, speed, *, size=(80, 40)):
        self.position = np.array(position, dtype=np.float32)
        self.speed = speed
        self.dir = angle  # Radians
        self.size = np.array(size)

    def move(self):
        pointing = np.array([np.cos(self.dir), np.sin(self.dir)])
        self.position += pointing * self.speed

    def steer(self, radians):
        self.dir += radians

    def get_corners(self):
        """
        Calculate the corners of this car
        
        :return: numpy array of shape (4, 2) representing the corners of the rectangle
        """
        size = self.size
        angle = self.dir
        position = self.position

        w, h = size[0] / 2, size[1] / 2
        corners = np.array([
            [-w, -h],
            [ w, -h],
            [ w,  h],
            [-w,  h]
        ])
        
        rotate_matrix = np.array([
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle),  np.cos(angle)]
        ])
        
        rotated_corners = corners @ rotate_matrix.T
        translated_corners = rotated_corners + position
        return translated_corners

    def get_sensor_points(self):
        """
        Get the 5 sensor starting points for this car.
        
        :return: list of numpy arrays of size 2 representing sensor points
        """
        size = self.size
        angle = self.dir
        position = self.position

        w, h = size[0] / 2, size[1] / 2
        points = np.array([
            [w,  h], # front-left
            [w, -h], # front-right
            [w,  0], # front-center
            [0,  h], # middle-right
            [0, -h], # middle-left
        ])

        rotate_matrix = np.array([
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle),  np.cos(angle)]
        ])

        rotated_points = points @ rotate_matrix.T
        translated_points = rotated_points + position

        return translated_points
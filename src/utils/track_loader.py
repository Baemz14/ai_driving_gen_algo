import numpy as np
from pathlib import Path
from PIL import Image
import json

TRACK_PATH = Path.cwd() / "track_textures"

def load_track(track_name, sim_width, sim_height):
    '''
    returns a numpy array representing the track texture
    all white pixels are drivable, all black pixels are non-drivable
    
    :param track_name: name of the track image file
    :param sim_width and sim_height: width and height of the simulation area for scaling the texture to fit the sim size
    :return: numpy array of shape (sim_height, sim_width, 1) 1 means drivable, 0 means non-drivable, spawn position, spawn angle, car width, car height
    '''
    global TRACK_PATH
    img_path = TRACK_PATH / track_name
    img = Image.open(img_path).convert("RGBA")
    img_size = img.size

    # resize to the velocity field size
    size = (sim_width, sim_height)
    if img_size != size:
        raise ValueError("track texture size does not match sim size")

    texture_data = np.array(img, dtype=np.float32)
    texture_data /= 255.0

    track_map = (texture_data[:, :, 0] > 0.5).astype(int)

    spawn_x = sim_width/2
    spawn_y = sim_height/2
    spawn_angle = 0.0
    car_width = 40
    car_height = 70
    breadcrumbs = []
    json_path = img_path.with_suffix('.json')
    if json_path.exists():
        with open(json_path, "r") as f:
            config = json.load(f)
            spawn_x = config["spawn_x"]
            spawn_y = config["spawn_y"]
            spawn_angle = config["spawn_angle"]
            car_width = config["car_width"]
            car_height = config["car_height"]
            breadcrumbs = config["breadcrumbs"]

    for breadcrumb in breadcrumbs:
        track_map[breadcrumb[1]][breadcrumb[0]] = 2

    return track_map, (spawn_x, spawn_y), spawn_angle, car_width, car_height, breadcrumbs
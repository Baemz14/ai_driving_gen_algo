from src.ai.neural_network import NeuralNetwork
from src.car_simulation.car_sim import CarSim
from src.gen_logger import GenLogger
import time
import numpy as np
import taichi as ti

class God:
    def __init__(self, car_sim=CarSim(sim_width=1280, sim_height=720, track_file="track-1.png"), *, conitnue_path=None):
        self.population_size = 200
        self.populations = []  # List to hold different populations of AIs
        self.sims = []  # List to hold different car simulations
        self.fit = np.zeros(shape=self.population_size, dtype=np.int32)
        self.generation_count = 0
        self.gen_logger = GenLogger()

        # mutation settings
        self.mutation_rate = 0.5
        self.mutation_strength = 0.5

        # Car Stats
        self.car_w = car_sim.car.size[0]
        self.car_h = car_sim.car.size[1]
        self.max_dist = np.float32(car_sim.max_distance)
        self.sim_width = car_sim.sim_width
        self.sim_height = car_sim.sim_height

        self.is_over = False

        # populate with random AIs
        for _ in range(self.population_size):
            weight1 = np.random.uniform(-1, 1, (5, 5))
            bias1 = np.random.uniform(-1, 1, 5)
            weight2 = np.random.uniform(-1, 1, (3, 5))
            bias2 = np.random.uniform(-1, 1, 3)

            self.populations.append(NeuralNetwork(weight1, bias1, weight2, bias2))
            self.sims.append(car_sim.clone())

        # performance log
        self.sensor_calc_time = 0.0
        self.do_something_time = 0.0

        # inititaize taichi and pass textures and uniforms
        ti.init(arch=ti.gpu)

        # The Track (Texture)
        shape = car_sim.sim_height, car_sim.sim_width
        self.gpu_track_tex = ti.field(dtype=ti.i32, shape=shape) 
        self.gpu_track_tex.from_numpy(car_sim.track_tex)

        #load continue path if not None
        if conitnue_path is not None:
            self.load_gen(conitnue_path)

        # breadcrumb fitness multiplier
        self.BC_MUL = 50

    def update_sims(self):
        self.is_over = True

        all_sensor_readings = np.zeros((self.population_size, 5), dtype=np.float32)
        car_positions = np.array([sim.car.position for sim in self.sims], dtype=np.float32)
        car_rotations = np.array([sim.car.dir for sim in self.sims], dtype=np.float32)

        # checks the data to be passed
        assert car_positions.shape == (self.population_size, 2), "car position shape is wong! >:<, esxpected {0} got {1}".format((self.population_size, 2), car_positions.shape)
        assert car_rotations.shape == (self.population_size,), "car rotation shape is wong! >:<, esxpected {0} got {1}".format((self.population_size), car_rotations.shape)

        # still lots of context switching to improve but for now it runs well
        sensor_calc_start = time.perf_counter()
        calc_all_sensor_readings(
            track_tex=self.gpu_track_tex,
            car_w=self.car_w,
            car_h=self.car_h,
            max_distance=self.max_dist,
            sim_width=self.sim_width,
            sim_height=self.sim_height,

            car_positions=car_positions,
            car_rotations=car_rotations,
            output_readings=all_sensor_readings
        )
        self.sensor_calc_time += time.perf_counter() - sensor_calc_start

        for i in range(self.population_size):
            sim = self.sims[i]
            sensor_reading = all_sensor_readings[i]
            nn = self.populations[i]

            if sim.is_over:
                self.fit[i] = sim.update_total + sim.bc_collected * self.BC_MUL
                continue
            self.is_over = False
            
            sensor_inputs = sensor_reading / sim.max_distance

            do_something_start = time.perf_counter()
            nn_output = nn.do_something(sensor_inputs)
            self.do_something_time += time.perf_counter() - do_something_start

            what_to_do = np.argmax(nn_output)

            if what_to_do == 0:
                sim.steer_left() # turn left
            elif what_to_do == 2:
                sim.steer_right() # turn right
            
            sim.update()

    def reset_sims(self):
        for sim in self.sims:
            sim.reset()
        self.is_over = False
        self.sensor_calc_time = 0.0
        self.do_something_time = 0.0

    def new_gen(self):
        if not self.is_over:
            return
        
        self.reset_sims()
        self._create_new_gen()
        self._log_gen()
        self.fit[:] = 0

    def _log_gen(self):
        self.gen_logger.log_generation(
            self.generation_count,
            self.fit,
            [survivor.get_dna() for survivor in self.populations[:5]],
            [all.get_dna() for all in self.populations]
        )
        self.generation_count += 1

    def save_gen_log(self):
        self._log_gen()
        self.gen_logger.save_to_disk()

    def load_gen(self, filepath):
        data = np.load(filepath)
        if data is None:
            raise FileNotFoundError
        
        gen_count = len(data['best_fitness'])
        all_dnas = data["all_dna"].flatten().reshape(gen_count, -1, 48)

        for i in range(self.population_size) and range(len(all_dnas[-1])):
            self.populations[i].set_dna(all_dnas[-1][i])

        self.generation_count = data["generation"][-1] + 1

    def _mutate(self, dna: np.ndarray, mutation_rate=0.1, mutation_strentgh=0.05):
        '''
        _mutate a dna strand based on the mutation rate and strength
        
        :param dna: the dna to _mutate
        :param mutation_rate: percentage of the value in the dna strand to _mutate
        :param mutation_strentgh: the maximum value of mutation

        :returns a new _mutated dna strand
        '''
        mask = np.random.random(dna.shape) < mutation_rate
        normal_noise = np.random.normal(0, mutation_strentgh, dna.size)

        dna[mask] += normal_noise[mask]
        return dna
    
    def _create_new_gen(self):
        sorted_index = np.argsort(self.fit)

        survivor = [self.populations[i] for i in sorted_index[-5:]]
        children_count = self.population_size-5
        children_per_survivor = children_count//5
        survivor_dna = [i.get_dna() for i in survivor]
        children_dna = [
            self._mutate(
                survivor_dna[i//children_per_survivor].copy(), 
                mutation_rate=self.mutation_rate, 
                mutation_strentgh=self.mutation_strength
            ) for i in range(children_count)
        ]

        for i in range(5):
            self.populations[i].set_dna(survivor_dna[i])
        for i in range(5, self.population_size):
            self.populations[i].set_dna(children_dna[i-5])

@ti.kernel
def calc_all_sensor_readings(
    track_tex: ti.template(), # type: ignore
    car_w: float,
    car_h: float,
    max_distance: float,
    sim_width: int,
    sim_height: int,

    car_positions: ti.types.ndarray(), # type: ignore
    car_rotations: ti.types.ndarray(), # type: ignore
    output_readings: ti.types.ndarray() # type: ignore
):
    w, h = car_w / 2, car_h / 2
    points = ti.Matrix([
        [w,  h, 1], # front-left
        [w, -h, 1], # front-right
        [w,  0, 1], # front-center
        [0,  h, 1], # middle-right
        [0, -h, 1], # middle-left
    ])
    
    for i in range(int(car_positions.shape[0])):
        pos_vec = ti.Vector((car_positions[i, 0], car_positions[i, 1]))
        transform_matrix = ti.Matrix([
            [ti.cos(car_rotations[i]), -ti.sin(car_rotations[i]), pos_vec[0]],
            [ti.sin(car_rotations[i]),  ti.cos(car_rotations[i]), pos_vec[1]],
            [                       0,                         0,          1]
        ])

        # find the sensor points
        transformed_points = points @ transform_matrix.transpose()

        for index in ti.static(range(5)):
            point = ti.Vector((transformed_points[index, 0], transformed_points[index, 1]))
            direction = point - pos_vec
            direction = ti.math.normalize(direction)

            is_hit_anything = False
            for dist in range(1, max_distance + 1):
                check_point = point + direction * dist
                x, y = int(check_point[0]), int(check_point[1])

                if (x < 0 or x >= sim_width or y < 0 or y >= sim_height):
                    output_readings[i, index] = dist
                    is_hit_anything = True
                    break
                if not track_tex[y, x]:
                    output_readings[i, index] = dist
                    is_hit_anything = True
                    break
            if not is_hit_anything:
                output_readings[i, index] = max_distance
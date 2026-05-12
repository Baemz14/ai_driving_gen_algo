## 17/12/2025 - made the game part

* **Goal:** what did i wanted to make today?<br>
make a working game but separate the game loop so later can simulate independent to time
* **Blocker:** What stupid thing broke?<br>
tried to make this in dearPyGui so i can have a ui, but cant even get it to draw a fucking rectangle
* **Fix:** How did I fix it? <br>
decided to remake the game in pygame, not so hard since i completely separate the game logic, and i just lazyly do all the drawing and user input in the same file since this is only for playing and testing the simulation, the main point of this project is the machine learning
* **Next:** What's for tomorrow? <br>
going to start implementing the neural network and genetic algorithm, and also the simulation for training 1000 at a time, sounds like a lot, ill focus on making the simulation first and just use a mock population

## ideas
* neural network: ill have 5 sensors a hidden layer that have 5 neurons, and 2 outputs for steer right or left in this frame
* genetic algorithm: first generation, ill spawn 1000 random dna and do the fitness test, pick the top 50, and create 1000 from those 50 with mutations, ill make lots of smaller mutation and the bigger mutations are rarer, ill also keep the top 50 the same to make sure its not getting dumber
* dna: ill store the weights and biases side by side

## the game
![gif of the game](media/2025-12-17.gif)
---
## 18/12/2025 - optimizing with taichi

after implementing the neural network and a simple god class(only creates random population no genetic algorithm yet), i tried to run the simulation with 100 nns, it runs poorly. A bit surprisizing since i thought i made the matrix mul using numpy, well then, im going to go make some performance logging, should be easy. 

So after an embarrasing amount of time and debugging later, i finally can see whats hogging the cpu.
![performance log, after running the simulation multiple times](media/perf-log-1.png)
so sensor calculation is the culprit, maybe because i had to loop over all the simulations to calc them. Im thinking about parralelizing all the sensor calculations, this means that i can also vectorize the neural networks looping. im going to learn to use taichi for this, i heard its a good parralelizing library, definetly better than that opengl whatever that is. (checkout my interactive fluid simulation using opengl --insert link here)

## Learning Taichi
learned taichi. Biggest blocker is passing the data to gpu, you know in python its hard to keep track of a data type and making sure a data is of type int8 or float32.

![performance log, after running the simulation multiple times](media/perf-log-2.png)

alright finally, that was worth it. Also, dont be too horified that the update time and the draw time dont even scratch 50% of total time, most of it are cpu wait time because i capped the fps to 60. So rn there is a lot of context switching, i can probably put all of the neural network decision making to gpu too so i dont have to read back the sensor readings from the gpu, but like, i mean, it runs fine so im not gonna do that, atleast for now.

---
## 20/12/2025 - implement genetic algorithm

## Genetic algorithm
ive implemented it, its cool to see that the cars are going further and further over time. Although, its struggling a lot on the right turn, welp ill take a look later thought. Its also very alrming that sometimes the generation lose fitness, even though i have made sure there is last gen's survivors copy, oh well. So to help with this, ive set on to create a logger or something to save the generations data to a file so i can view them later. I was thinking about using SQLite, but maybe i dont need that yet, Gemini recommend using numpy savez becuz its easy, well guess what, it was actually easy. See the fitness loss here https://youtu.be/rrJmTJ_olGU

## 2/1/2026 - implement breadcrumbs
the cars are getting stuck, theyve resorted to driving to the corner outer apex to get more fitness. So this is bad because all the pioneers that actually tried to steer along with the corner died earlier. So i leave some breadcrumbs where if the cars touch it, they will get extra fitness.

### Whats next?
the simulation is getting slower with 200 cars. Theres a lot of ontext switching. So maybe one day ill try to move more things into the gpu.

### fitness loss with lower population
i thought i fixed it. oh well.

---
## 13/5/2026 - for github post

this project is fine theres so many constext switching between the gpu and cpu that the training sim is only limited to 100 agents, the code is also pretty messy, if im gonna improve this ai ill do another project

### The ai learning hardest track (turned off breadcrumbs cuz it was slow)
![learning](media/car_training.gif)
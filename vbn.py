"""VBN: Virtual Basic Natural. Headless 2D baseline."""
from dataclasses import dataclass, field
import numpy as np
from habilis import Habilis

@dataclass
class Agent:
    pos: np.ndarray
    brain: Habilis = field(default_factory=Habilis)
    hunger: float = 0.0
    age: int = 0
    heading: float = 0.0
    motion: float = 0.0
    sound: tuple = (0., 0.)
    cooldown: int = 0
    generation: int = 1

class VBN:
    def __init__(self, seed=1, population=12):
        self.rng = np.random.default_rng(seed)
        self.agents = [Agent(self.rng.uniform(0, 100, 2), Habilis(seed=int(self.rng.integers(2**32)))) for _ in range(population)]
        self.prey = self.rng.uniform(0, 100, (25, 2))
        self.predators = self.rng.uniform(0, 100, (3, 2))
        self.tick = 0
        self.broadcast = (0., 0.)
        self.births = 0

    def sense(self, a):
        image = np.zeros((24, 24))
        c, s = np.cos(a.heading), np.sin(a.heading)
        f, side = np.indices((24,24))
        wx = a.pos[0] + c*f - s*(side-12)
        wy = a.pos[1] + s*f + c*(side-12)
        image[(wx<0)|(wx>100)|(wy<0)|(wy>100)] = .9
        for points, value in ((self.prey, .4), (self.predators, 1.), ([b.pos for b in self.agents if b is not a], .7)):
            for p in points:
                x, y = p - a.pos
                forward, side = c*x+s*y, -s*x+c*y
                if 0 <= forward < 24 and -12 <= side < 12:
                    image[int(forward), int(side+12)] = value
        audible = [(b.sound[1]/(1+np.linalg.norm(b.pos-a.pos)), b.sound[0]) for b in self.agents if b is not a]
        loudness, frequency = max(audible, default=(0.,0.))
        if self.broadcast[1] > 0:
            frequency, loudness = self.broadcast
        return np.r_[image.ravel(), a.motion, a.hunger/100, frequency, loudness]

    def step(self):
        self.tick += 1
        actions = [a.brain.step(self.sense(a)) for a in self.agents]
        for a, out in zip(self.agents, actions):
            a.heading += (out[1]-out[2])*.5
            a.motion = float(out[0])
            next_pos = a.pos + a.motion*np.array([np.cos(a.heading), np.sin(a.heading)])
            if np.any(next_pos <= 0) or np.any(next_pos >= 100):
                a.brain.reward(-1.0)
                a.pos = self.rng.uniform(1, 99, 2)
            else:
                a.pos = next_pos
            a.sound = (float(out[3]), float(out[4]))
            a.age += 1
            a.hunger += .04 + .08*a.motion
            a.cooldown = max(0, a.cooldown-1)
        if not self.agents:
            return
        positions = np.array([a.pos for a in self.agents])
        for i, p in enumerate(self.prey):
            d = p-positions
            nearest = np.argmin(np.linalg.norm(d, axis=1))
            v = d[nearest]
            next_pos = p + .65*v/max(np.linalg.norm(v), 1e-9)
            self.prey[i] = self.rng.uniform(1,99,2) if np.any(next_pos <= 0) or np.any(next_pos >= 100) else next_pos
            distances = np.linalg.norm(positions-self.prey[i], axis=1)
            if distances.min() < 1.2:
                a = self.agents[int(distances.argmin())]
                # Share food with every agent within five world units of the hunter.
                for b in self.agents:
                    if np.linalg.norm(b.pos-a.pos) <= 5:
                        relief = min(b.hunger,35)
                        b.hunger = max(0,b.hunger-35)
                        b.brain.reward(relief/35)
                self.prey[i] = self.rng.uniform(0, 100, 2)
        # Continuous proximity feedback, before lethal encounters.
        for a in self.agents:
            d_prey = np.min(np.linalg.norm(self.prey-a.pos, axis=1))
            d_predator = np.min(np.linalg.norm(self.predators-a.pos, axis=1))
            c, sn = np.cos(a.heading), np.sin(a.heading)
            delta = self.predators - a.pos
            forward = delta[:,0]*c + delta[:,1]*sn
            side = -delta[:,0]*sn + delta[:,1]*c
            visible = (forward >= 0) & (forward < 24) & (side >= -12) & (side < 12)
            fear = 0.0
            if np.any(visible):
                distance = np.min(np.linalg.norm(delta[visible], axis=1))
                fear = 0.15 + np.exp(-distance/10)
            reward = 0.3*np.exp(-d_prey/10) - np.exp(-d_predator/10) - fear
            wall = min(*a.pos, *(100-a.pos))
            reward -= .5*np.exp(-wall/4)
            reward -= .1*a.hunger/100
            # Social reinforcement: isolation is costly, company is rewarding.
            neighbors = sum(b is not a and np.linalg.norm(b.pos-a.pos) <= 12 for b in self.agents)
            reward += 0.8*(1-np.exp(-neighbors/3)) - 0.4*np.exp(-neighbors/2)
            a.brain.reward(float(reward))
        dead = set()
        for i,p in enumerate(self.predators):
            d = positions-p
            j = int(np.argmin(np.linalg.norm(d,axis=1)))
            self.predators[i] = np.clip(p+.2*d[j]/max(np.linalg.norm(d[j]),1e-9),0,100)
            if np.linalg.norm(self.predators[i]-positions[j]) < 1:
                dead.add(j)
        self.agents = [a for i,a in enumerate(self.agents) if i not in dead and a.hunger < 100]
        # Proximity-based reproduction baseline; no forced groups.
        children = []
        for i,a in enumerate(self.agents):
            if a.age < 100 or a.cooldown or a.hunger > 85:
                continue
            for b in self.agents[i+1:]:
                if b.age >= 100 and not b.cooldown and b.hunger <= 85 and np.linalg.norm(a.pos-b.pos)<1.2:
                    if len(self.agents)+len(children)>=100:
                        break
                    self.births += 1
                    children.append(Agent((a.pos+b.pos)/2, a.brain.offspring(b.brain), generation=max(a.generation,b.generation)+1))
                    a.cooldown = b.cooldown = 150
                    a.hunger += 10
                    b.hunger += 10
                    break
            if len(self.agents)+len(children)>=100:
                break
        self.agents.extend(children)

if __name__ == "__main__":
    world = VBN()
    for _ in range(2000):
        world.step()
        if world.tick % 100 == 0:
            print(world.tick, len(world.agents))
        if not world.agents:
            break

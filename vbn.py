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
    sound_phase: float = 0.0
    last_heard: float = 0.0

class VBN:
    def __init__(self, seed=1, population=12):
        self.rng = np.random.default_rng(seed)
        self.obstacles = np.column_stack((self.rng.uniform(8,92,(12,2)), self.rng.uniform(2,5,12)))
        self.agents = [Agent(self.free_position(), Habilis(seed=int(self.rng.integers(2**32)))) for _ in range(population)]
        self.prey = np.array([self.free_position() for _ in range(25)])
        self.predators = np.array([self.free_position() for _ in range(3)])
        self.tick = 0
        self.broadcast = (0., 0.)
        self.broadcast_phase = 0.0
        self.births = 0

    def clearance(self, p):
        return np.min(np.linalg.norm(self.obstacles[:,:2]-p,axis=1)-self.obstacles[:,2])

    def free_position(self):
        while True:
            p = self.rng.uniform(1,99,2)
            if self.clearance(p) > 1:
                return p

    def blocked(self, start, end):
        v = end-start
        t = np.clip((self.obstacles[:,:2]-start)@v/max(v@v,1e-12),0,1)
        return np.any(np.linalg.norm(self.obstacles[:,:2]-(start+t[:,None]*v),axis=1)<=self.obstacles[:,2])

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
        for ox,oy,radius in self.obstacles:
            image[(wx-ox)**2+(wy-oy)**2 <= radius**2] = .85
        signals = [b.sound[1]/(1+np.linalg.norm(b.pos-a.pos)) for b in self.agents if b is not a and b.sound_phase < .5]
        if self.broadcast_phase < .5:
            signals.append(self.broadcast[1])
        heard = min(1., sum(signals))
        previous = a.last_heard
        a.last_heard = heard
        return np.r_[image.ravel(), a.motion, a.hunger/100, heard, previous]

    def step(self):
        self.tick += 1
        # Scaled audio: 0.02 to 0.25 cycles per world tick (4–50 ticks per cycle).
        self.broadcast_phase = (self.broadcast_phase + .02 + .23*self.broadcast[0]) % 1
        for a in self.agents:
            a.sound_phase = (a.sound_phase + .02 + .23*a.sound[0]) % 1
        prey_before = [np.min(np.linalg.norm(self.prey-a.pos, axis=1)) for a in self.agents]
        positions_before = [a.pos.copy() for a in self.agents]
        actions = [a.brain.step(self.sense(a)) for a in self.agents]
        for i, (a, out, old_distance) in enumerate(zip(self.agents, actions, prey_before)):
            old_pos = positions_before[i]
            a.heading += (out[1]-out[2])*.5
            a.motion = float(out[0])
            next_pos = a.pos + a.motion*np.array([np.cos(a.heading), np.sin(a.heading)])
            if np.any(next_pos <= 0) or np.any(next_pos >= 100):
                a.brain.reward(-1.0)
                a.pos = self.free_position()
            elif self.blocked(a.pos,next_pos):
                a.brain.reward(-1.5)
                a.motion = 0.0
            else:
                a.pos = next_pos
            new_distance = np.min(np.linalg.norm(self.prey-a.pos, axis=1))
            if np.linalg.norm(a.pos-old_pos) <= 1.00001:
                reward = 8.0 * (old_distance-new_distance)
                old_danger = np.min(np.linalg.norm(self.predators-old_pos, axis=1))
                new_danger = np.min(np.linalg.norm(self.predators-a.pos, axis=1))
                reward += 9.0 * np.exp(-old_danger/10) * (new_danger-old_danger)
                mates = [positions_before[j] for j,b in enumerate(self.agents) if j != i and not b.cooldown]
                if not a.cooldown and mates and len(self.agents) < 20:
                    mates = np.asarray(mates)
                    old_mate = np.min(np.linalg.norm(mates-old_pos, axis=1))
                    new_mate = np.min(np.linalg.norm(mates-a.pos, axis=1))
                    reward += 10.0 * (old_mate-new_mate)
                a.brain.reward(float(reward))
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
            self.prey[i] = self.free_position() if np.any(next_pos <= 0) or np.any(next_pos >= 100) else (p if self.blocked(p,next_pos) else next_pos)
            distances = np.linalg.norm(positions-self.prey[i], axis=1)
            if distances.min() < 1.8:
                a = self.agents[int(distances.argmin())]
                # Share food with every agent within five world units of the hunter.
                for b in self.agents:
                    if np.linalg.norm(b.pos-a.pos) <= 5:
                        relief = min(b.hunger,35)
                        b.hunger = max(0,b.hunger-35)
                        b.brain.reward(8.0*relief/35)
                self.prey[i] = self.free_position()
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
            reward = 0.8*np.exp(-d_prey/10) - 0.9*np.exp(-d_predator/10) - 0.9*fear
            wall = min(*a.pos, *(100-a.pos))
            reward -= .5*np.exp(-wall/4)
            reward -= .6*np.exp(-max(0,self.clearance(a.pos))/2)
            reward -= .1*a.hunger/100
            # Social reinforcement: isolation is costly, company is rewarding.
            neighbors = sum(b is not a and np.linalg.norm(b.pos-a.pos) <= 12 for b in self.agents)
            reward += 0.8*(1-np.exp(-neighbors/3)) - 0.4*np.exp(-neighbors/2)
            a.brain.reward(float(reward))
        dead = set()
        for i,p in enumerate(self.predators):
            d = positions-p
            j = int(np.argmin(np.linalg.norm(d,axis=1)))
            target = np.clip(p+.45*d[j]/max(np.linalg.norm(d[j]),1e-9),0,100)
            if not self.blocked(p,target):
                self.predators[i] = target
            if np.linalg.norm(self.predators[i]-positions[j]) < 1.8:
                dead.add(j)
        self.agents = [a for i,a in enumerate(self.agents) if i not in dead and a.hunger < 100]
        # Proximity-based reproduction baseline; no forced groups.
        children = []
        for i,a in enumerate(self.agents):
            if a.cooldown:
                continue
            for b in self.agents[i+1:]:
                if not b.cooldown and np.linalg.norm(a.pos-b.pos)<=4 and not self.blocked(a.pos,b.pos):
                    if len(self.agents)+len(children)>=20:
                        break
                    self.births += 1
                    children.append(Agent((a.pos+b.pos)/2, a.brain.offspring(b.brain), generation=max(a.generation,b.generation)+1))
                    a.cooldown = b.cooldown = 50
                    a.brain.reward(10.0)
                    b.brain.reward(10.0)
                    a.hunger += 3
                    b.hunger += 3
                    break
            if len(self.agents)+len(children)>=20:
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

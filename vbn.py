"""VBN: two-team evolutionary arena."""
from dataclasses import dataclass, field
import numpy as np
from habilis import Habilis

@dataclass
class Agent:
    pos: np.ndarray
    brain: Habilis
    team: int
    heading: float = 0.
    motion: float = 0.
    sound: tuple = (0.,0.)
    sound_phase: float = 0.
    last_heard: float = 0.
    cooldown: int = 0
    generation: int = 1
    ammo: int = 5

@dataclass
class Arrow:
    pos: np.ndarray
    velocity: np.ndarray
    team: int
    life: int = 25

class VBN:
    def __init__(self, seed=1, population=20):
        self.rng = np.random.default_rng(seed)
        self.obstacles = np.column_stack((self.rng.uniform([38,8],[62,92],(8,2)),self.rng.uniform(2,4,8)))
        self.agents = []
        for i in range(min(20,population)):
            team = i % 2
            pos = self.rng.uniform([5+60*team,5],[35+60*team,95])
            self.agents.append(Agent(pos,Habilis(inputs=76,outputs=6,seed=int(self.rng.integers(2**32))),team,heading=team*np.pi))
        self.arrows = []
        self.ammo_packs = np.array([self.free_ammo_position() for _ in range(12)])
        self.tick = self.births = 0
        self.kills = [0,0]
        self.broadcast = (0.,0.)
        self.broadcast_phase = 0.

    def free_ammo_position(self):
        while True:
            p = self.rng.uniform(2,98,2)
            if np.all(np.linalg.norm(self.obstacles[:,:2]-p,axis=1)>self.obstacles[:,2]+1):
                return p

    def obstacle_hit(self,start,end):
        v = end-start
        t = np.clip((self.obstacles[:,:2]-start)@v/max(v@v,1e-12),0,1)
        return np.any(np.linalg.norm(self.obstacles[:,:2]-(start+t[:,None]*v),axis=1)<=self.obstacles[:,2])

    def sense(self,a):
        vision = np.zeros(36)
        targeted = np.zeros(36)
        nearest = np.full(36,np.inf)
        for b in self.agents:
            if b is a:
                continue
            delta = b.pos-a.pos
            d = np.linalg.norm(delta)
            angle = np.arctan2(delta[1],delta[0])
            k = int(((angle-a.heading+np.pi/36)%(2*np.pi))*36/(2*np.pi))%36
            strength = 1/(1+d/20)
            if d < nearest[k]:
                nearest[k] = d
                vision[k] = strength if b.team != a.team else -strength
            error = (angle+np.pi-b.heading+np.pi)%(2*np.pi)-np.pi
            if b.team != a.team and abs(error) <= np.pi/36 and not self.obstacle_hit(a.pos,b.pos):
                targeted[k] = max(targeted[k],strength)
        for p in self.ammo_packs:
            delta = p-a.pos
            d = np.linalg.norm(delta)
            k = int(((np.arctan2(delta[1],delta[0])-a.heading+np.pi/36)%(2*np.pi))*36/(2*np.pi))%36
            if d<nearest[k]:
                nearest[k] = d
                vision[k] = -.5/(1+d/20)
        angles = a.heading+np.arange(36)*2*np.pi/36
        rays = np.column_stack((np.cos(angles),np.sin(angles)))
        delta = self.obstacles[:,:2]-a.pos
        projection = rays@delta.T
        discriminant = self.obstacles[:,2]**2-np.sum(delta*delta,axis=1)+projection**2
        valid = (projection>0)&(discriminant>=0)
        distances = np.where(valid,projection-np.sqrt(np.maximum(discriminant,0)),np.inf).min(axis=1)
        mask = distances<nearest
        vision[mask] = .5/(1+np.maximum(0,distances[mask])/20)
        heard = min(1.,sum(b.sound[1] for b in self.agents if b is not a and b.sound_phase<.5)+(self.broadcast[1] if self.broadcast_phase<.5 else 0.))
        previous = a.last_heard
        a.last_heard = heard
        return np.r_[vision,targeted,a.motion,heard,previous,a.ammo/10]

    def step(self):
        self.tick += 1
        self.broadcast_phase = (self.broadcast_phase+.02+.23*self.broadcast[0])%1
        for a in self.agents:
            a.sound_phase = (a.sound_phase+.02+.23*a.sound[0])%1
        actions = []
        for a in self.agents:
            sensory = self.sense(a)
            a.last_input = sensory
            actions.append(a.brain.step(sensory))
        for a,out in zip(self.agents,actions):
            old_ammo_distance = np.min(np.linalg.norm(self.ammo_packs-a.pos,axis=1))
            a.heading += .5*(out[1]-out[2])
            direction = np.array([np.cos(a.heading),np.sin(a.heading)])
            a.motion = float(out[0])
            target = np.clip(a.pos+a.motion*direction,0,100)
            if self.obstacle_hit(a.pos,target):
                a.motion = 0.
                a.brain.reward(-.5)
            else:
                a.pos = target
            new_ammo_distance = np.min(np.linalg.norm(self.ammo_packs-a.pos,axis=1))
            ammo_need = 1.0-a.ammo/10.0
            a.brain.reward(float(8.0*ammo_need*(old_ammo_distance-new_ammo_distance)))
            a.sound = (float(out[3]),float(out[4]))
            a.cooldown = max(0,a.cooldown-1)
            if out[5]>.5 and a.ammo>0:
                a.ammo -= 1
                self.arrows.append(Arrow(a.pos.copy(),3*direction,a.team))
        for i,p in enumerate(self.ammo_packs):
            candidates = [a for a in self.agents if a.ammo<10 and np.linalg.norm(a.pos-p)<=1.5]
            if candidates:
                a = min(candidates,key=lambda a:np.linalg.norm(a.pos-p))
                need = 1.0-a.ammo/10.0
                a.ammo = min(10,a.ammo+5)
                a.brain.reward(8.0*need)
                self.ammo_packs[i] = self.free_ammo_position()
        dead = set()
        reinforcements = []
        remaining = []
        for arrow in self.arrows:
            end = arrow.pos+arrow.velocity
            if self.obstacle_hit(arrow.pos,end):
                continue
            hits = []
            for i,a in enumerate(self.agents):
                if i in dead or a.team == arrow.team:
                    continue
                t = np.clip((a.pos-arrow.pos)@arrow.velocity/(arrow.velocity@arrow.velocity),0,1)
                if np.linalg.norm(a.pos-(arrow.pos+t*arrow.velocity))<=.8:
                    hits.append((t,i))
            if hits:
                _,i = min(hits)
                dead.add(i)
                self.kills[arrow.team] += 1
                for j,b in enumerate(self.agents):
                    if j not in dead and b.team == arrow.team:
                        b.brain.reward(10.)
                self.agents[i].brain.reward(-10.)
                parents = [b for j,b in enumerate(self.agents) if j not in dead and b.team == arrow.team]
                if parents:
                    p = parents[int(self.rng.integers(len(parents)))]
                    q = parents[int(self.rng.integers(len(parents)))]
                    reinforcements.append(Agent(p.pos.copy(),p.brain.offspring(q.brain),p.team,heading=p.heading,cooldown=50,generation=max(p.generation,q.generation)+1))
                    self.births += 1
            else:
                arrow.pos = end
                arrow.life -= 1
                if arrow.life>0 and np.all(end>=0) and np.all(end<=100):
                    remaining.append(arrow)
        self.arrows = remaining
        self.agents = [a for i,a in enumerate(self.agents) if i not in dead]
        self.agents.extend(reinforcements)
        children = []
        counts = [sum(a.team==t for a in self.agents) for t in range(2)]
        for i,a in enumerate(self.agents):
            if a.cooldown or counts[a.team]>=20 or len(self.agents)+len(children)>=20:
                continue
            for b in self.agents[i+1:]:
                if b.team==a.team and not b.cooldown and np.linalg.norm(a.pos-b.pos)<=4 and not self.obstacle_hit(a.pos,b.pos):
                    a.cooldown = b.cooldown = 50
                    a.brain.reward(5.)
                    b.brain.reward(5.)
                    children.append(Agent((a.pos+b.pos)/2,a.brain.offspring(b.brain),a.team,cooldown=50,generation=max(a.generation,b.generation)+1))
                    counts[a.team]+=1
                    self.births+=1
                    break
        self.agents.extend(children)

    @property
    def finished(self):
        return len({a.team for a in self.agents})<2

if __name__ == "__main__":
    world = VBN()
    for _ in range(2000):
        world.step()
        if world.tick%100==0 or world.finished:
            print(world.tick,len(world.agents),world.kills)
        if world.finished:
            break

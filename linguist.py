"""Online categorical model of sound/context associations, not literal translation."""
import numpy as np

class Linguist:
    labels = ("approach enemy","retreat from enemy","seek ammo","shoot","approach speaker","move away from speaker")
    def __init__(self):
        self.count = np.zeros((2,8,4,6))
        self.total = np.zeros((2,8,4))
        self.baseline = np.zeros((2,6))
        self.samples = np.zeros(2)
        self.pending = []
        self.interval = 10

    def observe(self,world):
        if world.tick % self.interval:
            return
        if world.tick == self.interval:
            self.pending.clear()
        current = {id(a):a for a in world.agents}
        for due,speaker,key,pos,receivers,context in self.pending:
            if due != world.tick:
                continue
            a = current.get(id(speaker))
            if a is None:
                continue
            enemy,ammo,stock = context
            enemies = [np.linalg.norm(b.pos-a.pos) for b in world.agents if b.team!=a.team]
            d = min(enemies,default=enemy)
            m = min(np.linalg.norm(world.ammo_packs-a.pos,axis=1))
            changes = [d<enemy-.5,d>enemy+.5,m<ammo-.5,a.ammo<stock,False,False]
            responses = []
            for b,old in receivers:
                if id(b) in current:
                    responses.append(np.linalg.norm(b.pos-pos)-old)
            if responses:
                changes[4] = np.mean(responses)<-.5
                changes[5] = np.mean(responses)>.5
            y = np.asarray(changes,dtype=float)
            self.count[key] += y
            self.total[key] += 1
            self.baseline[key[0]] += y
            self.samples[key[0]] += 1
        self.pending = [p for p in self.pending if p[0]>world.tick]
        for a in world.agents[(world.tick//self.interval)%4::4]:
            if a.sound[1]<.1:
                continue
            key = self.key(a)
            enemy = min((np.linalg.norm(b.pos-a.pos) for b in world.agents if b.team!=a.team),default=100.)
            ammo = min(np.linalg.norm(world.ammo_packs-a.pos,axis=1))
            receivers = [(b,np.linalg.norm(b.pos-a.pos)) for b in world.agents if b is not a and b.team==a.team]
            self.pending.append((world.tick+self.interval,a,key,a.pos.copy(),receivers,(enemy,ammo,a.ammo)))

    def key(self,a):
        return (a.team,min(7,int(a.sound[0]*8)),min(3,int(a.sound[1]*4)))

    def translate(self,a):
        key = self.key(a)
        n = self.total[key]
        if n<20 or a.sound[1]<.1:
            return "Unknown / collecting samples"
        p = (self.count[key]+1)/(n+2)
        base = (self.baseline[a.team]+1)/(self.samples[a.team]+2)
        lift = p-base
        i = int(np.argmax(lift))
        if lift[i]<.08:
            return f"No clear meaning (n={int(n)})"
        return f"Possible: {self.labels[i]} | association +{lift[i]:.0%} | n={int(n)}"

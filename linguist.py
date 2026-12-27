"""Sample raw sensory inputs and sound outputs without language inference."""
import json
from collections import deque

class Linguist:
    def __init__(self):
        self.records = deque(maxlen=2048)
        self.trial = 0
        self.last_tick = -1

    def observe(self,world):
        if world.tick < self.last_tick:
            self.trial += 1
        self.last_tick = world.tick
        if world.tick % 10:
            return
        for i,a in enumerate(world.agents):
            if not hasattr(a,"last_input") or a.sound[1] <= .1:
                continue
            record = {"trial":self.trial,"tick":world.tick,"agent":i,"team":a.team,
                      "input":a.last_input.round(3).tolist(),
                      "sound":[round(float(x),3) for x in a.sound]}
            self.records.append(record)

    def translate(self,a):
        return f"Raw sound log | {len(self.records)} samples"

    def save(self,path="sound_log.jsonl"):
        with open(path,"w",encoding="utf-8") as f:
            for record in self.records:
                f.write(json.dumps(record,separators=(",",":"))+"\n")

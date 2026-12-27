"""On-demand sound/context dictionary; no background training."""
import numpy as np
import json

class Linguist:
    def __init__(self):
        self.dictionary = {}
        self.last = None

    def observe(self,world):
        pass

    def translate(self,a,tick):
        if not hasattr(a,"last_input"):
            return "Waiting for input"
        x = a.last_input
        key = (a.team,min(7,int(a.sound[0]*8)),min(3,int(a.sound[1]*4)))
        stamp = (id(a),tick)
        if stamp != self.last:
            self.last = stamp
            n,mean = self.dictionary.get(key,(0,np.zeros(len(x))))
            n += 1
            mean += (x-mean)/n
            self.dictionary[key] = (n,mean)
        n,mean = self.dictionary[key]
        if n<5:
            return f"Learning sound context ({n}/5)"
        context = []
        if mean[75]<.3:
            context.append("ขาดแคลน")
        if np.max(mean[36:72])>.15:
            context.append("อันตราย")
        if np.max(mean[:36])>.15:
            context.append("กีดขวาง")
        if np.min(mean[:36])<-.15:
            context.append("ใกล้")
        if mean[72]>.4:
            context.append("เดิน")
        if mean[75]<.05:
            context.append("หมด")
        elif mean[75]>.85:
            context.append("พร้อม")
        if mean[72]<.15:
            context.append("หยุด")
        if mean[73]>.7:
            context.append("ดัง")
        if mean[73]<.1:
            context.append("เงียบ")
        if mean[73]-mean[74]>.3:
            context.append("เสียง")
        if np.max(mean[36:72])>.5:
            context.append("ภัย")
        if mean[0]>.3:
            context.append("หน้า")
        if mean[18]>.3:
            context.append("หลัง")
        return "Possible context: "+(", ".join(context) or "ไม่ทราบ")+f" | n={n}"

    def save(self,path="sound_dictionary.json"):
        with open(path,"w",encoding="utf-8") as f:
            json.dump({str(k):{"samples":n,"mean_input":m.round(3).tolist()} for k,(n,m) in self.dictionary.items()},f)

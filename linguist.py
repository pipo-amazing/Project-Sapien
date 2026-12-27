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
            context.append("กระสุนใกล้หมด")
        if np.max(mean[36:72])>.15:
            context.append("กำลังถูกคุกคาม")
        if np.max(mean[:36])>.15:
            context.append("มีศัตรูหรือสิ่งกีดขวางใกล้ ๆ")
        if np.min(mean[:36])<-.15:
            context.append("มีเพื่อนร่วมทีมหรือกระสุนใกล้ ๆ")
        if mean[72]>.4:
            context.append("กำลังเคลื่อนที่")
        if mean[75]<.05:
            context.append("กระสุนหมด")
        elif mean[75]>.85:
            context.append("กระสุนเพียงพอ")
        if mean[72]<.15:
            context.append("หยุดนิ่ง")
        if mean[73]>.7:
            context.append("ได้ยินเสียงดัง")
        if mean[73]<.1:
            context.append("รอบตัวเงียบ")
        if mean[73]-mean[74]>.3:
            context.append("เพิ่งได้ยินเสียง")
        if np.max(mean[36:72])>.5:
            context.append("ภัยใกล้ตัว")
        if mean[0]>.3:
            context.append("มีบางอย่างอยู่ด้านหน้า")
        if mean[18]>.3:
            context.append("มีบางอย่างอยู่ด้านหลัง")
        return "Possible context: "+(", ".join(context) or "ยังไม่ชัดเจน")+f" | n={n}"

    def save(self,path="sound_dictionary.json"):
        with open(path,"w",encoding="utf-8") as f:
            json.dump({str(k):{"samples":n,"mean_input":m.round(3).tolist()} for k,(n,m) in self.dictionary.items()},f)

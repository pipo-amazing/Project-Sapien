"""Live VBN viewer. Switch views without resetting the simulation."""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from vbn import VBN

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=1)
    args = parser.parse_args()
    world = VBN(seed=args.seed)
    fig = plt.figure(figsize=(10, 8))
    mode = [False]
    paused = [False]
    generation = [1]
    ax = [fig.add_subplot(111)]
    def key(event):
        if event.key in ("2", "3"):
            mode[0] = event.key == "3"
            ax[0].remove()
            ax[0] = fig.add_subplot(111, projection="3d" if mode[0] else None)
        elif event.key == " ":
            paused[0] = not paused[0]
    fig.canvas.mpl_connect("key_press_event", key)
    def draw(_):
        nonlocal world
        if not paused[0]:
            for _ in range(max(1,args.steps)):
                if not world.agents:
                    generation[0] += 1
                    world = VBN(seed=args.seed+generation[0]-1)
                world.step()
        a = ax[0]
        a.clear()
        a.set_xlim(0,100)
        a.set_ylim(0,100)
        if mode[0]:
            a.set_zlim(0,10)
            a.set_box_aspect((1,1,.2))
        else:
            a.set_aspect("equal")
        def plot(points, c, label, size):
            points = np.asarray(points).reshape(-1,2)
            if len(points):
                if mode[0]:
                    a.scatter(points[:,0],points[:,1],np.zeros(len(points)),c=c,label=label,s=size,depthshade=False)
                else:
                    a.scatter(points[:,0],points[:,1],c=c,label=label,s=size)
        plot(world.prey,"green","Prey",20)
        plot(world.predators,"red","Predators",70)
        plot([b.pos for b in world.agents],"royalblue","Habilis",40)
        for b in world.agents:
            x,y = b.pos
            dx,dy = 2*np.cos(b.heading),2*np.sin(b.heading)
            if mode[0]:
                a.plot([x,x+dx],[y,y+dy],[0,0],color="navy")
            else:
                a.plot([x,x+dx],[y,y+dy],color="navy")
                if b.sound[1]>.1:
                    a.add_patch(plt.Circle((x,y),2+b.sound[1]*5,fill=False,color="purple",alpha=.4))
        a.set_title(f"VBN | Trial {generation[0]} | Tick {world.tick} | Population {len(world.agents)}")
        a.legend(loc="upper right")
        fig.suptitle("2: top view | 3: perspective | Space: pause/resume")
    animation = FuncAnimation(fig,draw,interval=50,cache_frame_data=False)
    plt.show()

if __name__ == "__main__":
    main()

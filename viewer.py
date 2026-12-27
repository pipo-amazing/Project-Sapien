"""Live VBN viewer. Switch views without resetting the simulation."""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont, features
import sys
import subprocess
import io
from functools import lru_cache
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib import font_manager

def configure_fonts():
    for family in ('Thonburi', 'Sukhumvit Set', 'Noto Sans Thai', 'Tahoma', 'Leelawadee UI', 'Garuda', 'Loma'):
        try:
            path = font_manager.findfont(family, fallback_to_default=False)
            from matplotlib.ft2font import FT2Font
            if FT2Font(path).get_char_index(ord('ก')):
                plt.rcParams['font.family'] = [family, 'DejaVu Sans']
                return path
        except (ValueError, OSError, RuntimeError):
            continue
    print('Thai font not found; install Noto Sans Thai and restart.')
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, Button
from vbn import VBN
from linguist import Linguist
from mpl_toolkits.mplot3d import proj3d
import sounddevice as sd

def main():
    thai_font = configure_fonts()
    @lru_cache(maxsize=128)
    def shaped_text(meaning):
        if sys.platform == 'darwin' and __import__('importlib.util',fromlist=['find_spec']).find_spec('AppKit') is not None:
            from AppKit import NSAttributedString, NSFont, NSFontAttributeName, NSColor, NSForegroundColorAttributeName, NSImage, NSBitmapImageRep, NSPNGFileType
            from Foundation import NSMakeRect, NSMakeSize
            attrs = {NSFontAttributeName: NSFont.fontWithName_size_('Thonburi',24) or NSFont.systemFontOfSize_(24), NSForegroundColorAttributeName:NSColor.blackColor()}
            text = NSAttributedString.alloc().initWithString_attributes_(meaning,attrs)
            size = text.size()
            img = NSImage.alloc().initWithSize_(NSMakeSize(size.width+8,size.height+8))
            img.lockFocus()
            text.drawInRect_(NSMakeRect(4,4,size.width,size.height))
            img.unlockFocus()
            rep = NSBitmapImageRep.imageRepWithData_(img.TIFFRepresentation())
            return np.asarray(Image.open(io.BytesIO(bytes(rep.representationUsingType_properties_(NSPNGFileType,{})))).convert('RGBA'))
        if not thai_font or not features.check('raqm'):
            return None
        font = ImageFont.truetype(thai_font,24,layout_engine=ImageFont.Layout.RAQM)
        bounds = font.getbbox(meaning)
        im = Image.new('RGBA',(max(1,bounds[2]-bounds[0]+8),max(1,bounds[3]-bounds[1]+8)))
        ImageDraw.Draw(im).text((4-bounds[0],4-bounds[1]),meaning,font=font,fill='black')
        return np.asarray(im)
    def show_meaning(ax, header, meaning):
        ax.set_xlabel(header)
        try:
            bitmap = shaped_text(meaning)
        except Exception:
            bitmap = None
        if bitmap is None:
            ax.set_xlabel(header+'\nThai renderer unavailable')
            return
        ax.add_artist(AnnotationBbox(OffsetImage(bitmap,zoom=.5),(.5,-.12),xycoords='axes fraction',frameon=False,annotation_clip=False))
    # Matplotlib does not reliably shape Thai combining marks. Render the
    # dictionary label through the OS text shaper when Pillow RAQM is available.
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=1)
    args = parser.parse_args()
    world = VBN(seed=args.seed)
    fig = plt.figure(figsize=(10, 8))
    fig.subplots_adjust(bottom=.24)
    linguist = Linguist()
    listening = [True]
    listen = Button(fig.add_axes([.02,.07,.15,.08]), 'Listen ON')
    def toggle_listen(_):
        listening[0] = not listening[0]
        listen.label.set_text('Listen ON' if listening[0] else 'Listen OFF')
    listen.on_clicked(toggle_listen)
    speed = Slider(fig.add_axes([.25,.025,.50,.025]), 'Speed x', .1, 20, valinit=min(20,max(.1,args.steps)), valstep=.1)
    talking = [False]
    freq = Slider(fig.add_axes([.2,.12,.55,.03]), 'Talk Hz', 150, 2000, valinit=500)
    amp = Slider(fig.add_axes([.2,.07,.55,.03]), 'Amplitude', 0, 1, valinit=.5)
    talk = Button(fig.add_axes([.78,.07,.17,.08]), 'Talk OFF')
    def toggle(_):
        talking[0] = not talking[0]
        talk.label.set_text('Talk ON' if talking[0] else 'Talk OFF')
    talk.on_clicked(toggle)
    mode = [False]
    paused = [False]
    generation = [1]
    ax = [fig.add_subplot(111)]
    cursor = [None]
    tracked = [None]
    stop_track = Button(fig.add_axes([.02,.16,.15,.06]), 'Stop Track')
    def stop_tracking(_):
        tracked[0] = None
        tone[0] = (0.,0.)
    stop_track.on_clicked(stop_tracking)
    def select_agent(event):
        if event.button != 1 or event.inaxes is not ax[0] or not world.agents:
            return
        positions = np.array([b.pos for b in world.agents])
        if mode[0]:
            px,py,_ = proj3d.proj_transform(positions[:,0],positions[:,1],np.zeros(len(positions)),ax[0].get_proj())
            positions = np.column_stack((px,py))
        pixels = ax[0].transData.transform(positions)
        distances = np.linalg.norm(pixels-[event.x,event.y],axis=1)
        j = int(np.argmin(distances))
        if distances[j] <= 15:
            tracked[0] = world.agents[j]
    fig.canvas.mpl_connect('button_press_event',select_agent)
    tone = [(0., 0.)]
    phase = [0.]
    def audio(outdata, frames, time, status):
        frequency, amplitude = tone[0]
        hz = 150 + 1850*frequency
        t = phase[0] + np.arange(frames)*2*np.pi*hz/44100
        outdata[:,0] = (0.08*amplitude*np.sin(t)).astype(np.float32)
        phase[0] = (t[-1]+2*np.pi*hz/44100) % (2*np.pi)
    def move(event):
        cursor[0] = (event.x, event.y) if event.inaxes is ax[0] else None
    def leave(event):
        cursor[0] = None
        if tracked[0] is None:
            tone[0] = (0.,0.)
    fig.canvas.mpl_connect('motion_notify_event', move)
    fig.canvas.mpl_connect('figure_leave_event', leave)
    stream = None
    try:
        stream = sd.OutputStream(samplerate=44100, channels=1, dtype='float32', callback=audio)
        stream.start()
    except Exception as exc:
        print(f'Audio unavailable: {exc}')
    def key(event):
        if event.key in ("2", "3"):
            mode[0] = event.key == "3"
            ax[0].remove()
            ax[0] = fig.add_subplot(111, projection="3d" if mode[0] else None)
        elif event.key == " ":
            paused[0] = not paused[0]
    fig.canvas.mpl_connect("key_press_event", key)
    tick_credit = [0.]
    def draw(frame):
        nonlocal world
        if not paused[0]:
            tick_credit[0] += speed.val
            steps = int(tick_credit[0]+1e-9)
            tick_credit[0] -= steps
            for _ in range(steps):
                if world.finished:
                    generation[0] += 1
                    world = VBN(seed=args.seed+generation[0]-1)
                    linguist.last = None
                world.broadcast = ((freq.val-150)/1850, amp.val) if talking[0] else (0.,0.)
                world.step()
        a = ax[0]
        if frame % 2 and cursor[0] is None and tracked[0] is None:
            return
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
        for ox,oy,radius in world.obstacles:
            if mode[0]:
                theta = np.linspace(0,2*np.pi,65)
                a.plot(ox+radius*np.cos(theta),oy+radius*np.sin(theta),np.zeros_like(theta),color="gray",linewidth=3)
            else:
                a.add_patch(plt.Circle((ox,oy),radius,color="gray",alpha=.8))
        plot(world.ammo_packs,"gold","Ammo",35)
        for team,color in enumerate(("royalblue","crimson")):
            plot([b.pos for b in world.agents if b.team==team],color,f"Team {team+1}",90)
            plot([b.pos for b in world.arrows if b.team==team],color,f"Arrows {team+1}",8)
        for b in world.agents:
            x,y = b.pos
            if not mode[0]:
                a.text(x,y+1.5,f'G{b.generation} | {b.ammo}/10',fontsize=6,ha='center')
            else:
                a.text(x,y,1.5,f'G{b.generation} | {b.ammo}/10',fontsize=6,ha='center')
            dx,dy = 2*np.cos(b.heading),2*np.sin(b.heading)
            if mode[0]:
                a.plot([x,x+dx],[y,y+dy],[0,0],color="navy")
                if listening[0] and b.sound[1]>.1:
                    angles = np.linspace(0,2*np.pi,65)
                    radius = 2+b.sound[1]*5
                    a.plot(x+radius*np.cos(angles),y+radius*np.sin(angles),np.zeros_like(angles),color="purple",alpha=.4)
            else:
                a.plot([x,x+dx],[y,y+dy],color="navy")
                if b.sound[1]>.1:
                    a.add_patch(plt.Circle((x,y),2+b.sound[1]*5,fill=False,color="purple",alpha=.4))
        a.set_title(f"VBN | Trial {generation[0]} | Tick {world.tick} | A {sum(b.team==0 for b in world.agents)} | B {sum(b.team==1 for b in world.agents)} | Kills {world.kills} | Births {world.births}")
        tone[0] = (0.,0.)
        if tracked[0] is not None and not any(b is tracked[0] for b in world.agents):
            tracked[0] = None
        if tracked[0] is not None and listening[0]:
            b = tracked[0]
            tone[0] = b.sound
            x,y = b.pos
            if mode[0]:
                a.scatter([x],[y],[0],s=220,facecolors='none',edgecolors='green',depthshade=False)
            else:
                a.scatter([x],[y],s=220,facecolors='none',edgecolors='green')
            meaning = linguist.translate(b,world.tick) if b.sound[1]>.1 else 'Silent'
            show_meaning(a,f'Tracking Habilis | {150+1850*b.sound[0]:.0f} Hz | amplitude {b.sound[1]:.2f}',meaning)
        elif listening[0] and cursor[0] is not None and world.agents:
            positions = np.array([b.pos for b in world.agents])
            if mode[0]:
                px, py, _ = proj3d.proj_transform(positions[:,0], positions[:,1], np.zeros(len(positions)), a.get_proj())
                positions = np.column_stack((px,py))
            pixels = a.transData.transform(positions)
            distances = np.linalg.norm(pixels-np.asarray(cursor[0]), axis=1)
            # Hit-test the same sound radius drawn around each agent.
            inside = []
            for k, b in enumerate(world.agents):
                if b.sound[1] <= .1:
                    continue
                radius = 2+b.sound[1]*5
                if not mode[0]:
                    point = a.transData.inverted().transform(cursor[0])
                    d = np.linalg.norm(point-b.pos)
                    if d <= radius:
                        inside.append((d/radius,k))
                else:
                    angles = np.linspace(0,2*np.pi,65)
                    x,y = b.pos
                    px,py,_ = proj3d.proj_transform(x+radius*np.cos(angles),y+radius*np.sin(angles),np.zeros_like(angles),a.get_proj())
                    from matplotlib.path import Path
                    polygon = a.transData.transform(np.column_stack((px,py)))
                    if Path(polygon).contains_point(cursor[0]):
                        inside.append((distances[k],k))
            if inside:
                j = min(inside)[1]
                b = world.agents[j]
                tone[0] = b.sound
                show_meaning(a,f'Listening: Habilis {j} | {150+1850*b.sound[0]:.0f} Hz | amplitude {b.sound[1]:.2f}',linguist.translate(b,world.tick))
        # Team and ammo colors are fixed; avoid rebuilding legend each frame.
        fig.suptitle("2: top view | 3: perspective | Space: pause/resume")
    animation = FuncAnimation(fig,draw,interval=100,cache_frame_data=False)
    try:
        plt.show()
    finally:
        linguist.save()
        if stream is not None:
            stream.close()

if __name__ == "__main__":
    main()

import sys,tkinter as tk
from scene_gs import Scene,config
from compare import Trial
from viewer import Window
from PIL import ImageTk
sys.argv.append("--demo")
session=Trial(Scene(config()),12014,True)
root=tk.Tk()
app=Window(root,session)
root.after(100,app.start)
def finish():
    if session.step_index<10 and session.status!='failed':
        root.after(250,finish)
        return
    print('live ticks',session.step_index,session.status,session.online.count,flush=True)
    ImageTk.getimage(app.images['world']).save('live.png')
    app.close()
root.after(300,finish)
root.after(25000,app.close)
root.mainloop()
assert session.step_index>=10

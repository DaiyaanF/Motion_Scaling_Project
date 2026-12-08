#!/usr/bin/env python3
"""On-screen motion scale readout for the Goovis (bezier_collector.py --show-scale).

Plain text drawn in two small always-on-top windows over the AMBF stereo
window: one in each eye's half of the side-by-side image, at the same spot,
so the number reads flat at screen depth. Nothing is added to the simulator.

The collector starts this script and writes one line per update to its stdin:
"1.5x" shows that text, an empty line hides it. When stdin closes (the
collector exits) the overlay closes too.

Test the placement on its own (AMBF can be running):
    python scale_overlay.py --demo
    python scale_overlay.py --demo --output DP-2 --y 80 --font-size 48
"""
import argparse
import re
import subprocess
import sys
import threading
import tkinter as tk

# Monitor the Goovis is plugged into (xrandr name) and its layout:
# side-by-side stereo, left eye in the left half, right eye in the right half.
GOOVIS_OUTPUT = 'DP-7'
TOP_OFFSET_PX = 60       # distance of the text from the top of each eye's image
FONT_SIZE_PX = 44
REFRESH_MS = 33          # ~30 Hz
RAISE_MS = 500           # keep the windows above the AMBF window


def monitor_geometry(output):
    """(x, y, width, height) of an xrandr monitor, e.g. 'DP-7'."""
    text = subprocess.run(['xrandr', '--listmonitors'], capture_output=True, text=True).stdout
    for line in text.splitlines():
        m = re.search(r'(\d+)/\d+x(\d+)/\d+\+(-?\d+)\+(-?\d+)\s+(\S+)\s*$', line)
        if m and m.group(5) == output:
            w, h, x, y = (int(m.group(i)) for i in (1, 2, 3, 4))
            return x, y, w, h
    names = re.findall(r'\s(\S+)\s*$', text, re.M)
    raise SystemExit(f'Monitor {output} not found (xrandr lists: {", ".join(names[1:])}). '
                     f'Pass --output with the Goovis monitor name.')


class Overlay:
    def __init__(self, geometry, top, font_size):
        self.mx, self.my, self.mw, self.mh = geometry
        self.top = top
        self.root = tk.Tk()
        self.root.withdraw()
        self.text = ''
        self.shown = None
        self.windows, self.labels = [], []
        for _ in range(2):  # left eye, right eye
            w = tk.Toplevel(self.root)
            w.overrideredirect(True)
            w.attributes('-topmost', True)
            w.configure(bg='black')
            lab = tk.Label(w, text='', fg='white', bg='black',
                           font=('DejaVu Sans Mono', -font_size, 'bold'), padx=14, pady=4)
            lab.pack()
            w.withdraw()
            self.windows.append(w)
            self.labels.append(lab)
        self.root.after(REFRESH_MS, self._refresh)
        self.root.after(RAISE_MS, self._raise)

    def set(self, text):
        self.text = text

    def _refresh(self):
        if self.text != self.shown:
            half = self.mw // 2
            for eye, (w, lab) in enumerate(zip(self.windows, self.labels)):
                if not self.text:
                    w.withdraw()
                    continue
                lab.configure(text=self.text)
                w.update_idletasks()
                ww = lab.winfo_reqwidth()
                x = self.mx + eye * half + (half - ww) // 2
                w.geometry(f'+{x}+{self.my + self.top}')
                w.deiconify()
                w.lift()
            self.shown = self.text
        self.root.after(REFRESH_MS, self._refresh)

    def _raise(self):
        if self.shown:
            for w in self.windows:
                w.lift()
        self.root.after(RAISE_MS, self._raise)

    def quit(self):
        self.root.after(0, self.root.destroy)


def read_stdin(overlay):
    for line in sys.stdin:
        overlay.set(line.strip())
    overlay.quit()


def demo(overlay):
    values = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 2.0, 1.0]
    i = 0

    def step():
        nonlocal i
        overlay.set(f'{values[i % len(values)]:.1f}x')
        i += 1
        overlay.root.after(700, step)
    step()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--output', default=GOOVIS_OUTPUT, help=f'xrandr monitor of the Goovis (default {GOOVIS_OUTPUT})')
    ap.add_argument('--y', type=int, default=TOP_OFFSET_PX, help='pixels from the top of the image')
    ap.add_argument('--font-size', type=int, default=FONT_SIZE_PX, help='text height in pixels')
    ap.add_argument('--demo', action='store_true', help='cycle through example values (Ctrl+C to stop)')
    a = ap.parse_args()
    overlay = Overlay(monitor_geometry(a.output), a.y, a.font_size)
    if a.demo:
        demo(overlay)
    else:
        threading.Thread(target=read_stdin, args=(overlay,), daemon=True).start()
    try:
        overlay.root.mainloop()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()

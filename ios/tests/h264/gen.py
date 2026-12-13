# writes aus.bin: [4-byte big-endian length][Annex-B access unit]... from libx264 (zerolatency, like the phone's encoder)
import fractions, struct, sys, av, numpy as np
c = av.CodecContext.create("libx264", "w"); c.width, c.height, c.pix_fmt = 1280, 720, "yuv420p"
c.time_base = fractions.Fraction(1, 30); c.options = {"tune": "zerolatency", "bframes": "0", "g": "30"}; c.open()
out = []
for i in range(90):
    f = av.VideoFrame.from_ndarray(np.full((720, 1280, 3), (i * 2) % 255, np.uint8), format="bgr24").reformat(format="yuv420p"); f.pts = i
    out += [bytes(p) for p in c.encode(f)]
out += [bytes(p) for p in c.encode(None)]
with open(sys.argv[1], "wb") as fh:
    for au in out: fh.write(struct.pack(">I", len(au)) + au)
print(len(out), "access units")

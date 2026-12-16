#!/usr/bin/env python3
"""Scan the centaur UNet package (unet.dgc) in 4 MB windows for the 3x3-conv tap
correlation profile at lag 32*Cin (ky,kx,cin input order). Found nothing (see FINDINGS).
"""
import numpy as np
b=np.memmap('unet.dgc',np.uint8,'r')
W=4_194_304; hits=[]
for lo in range(1_572_864, 870_102_464-W, W):
    x=np.array(b[lo:lo+W]).astype(np.float32)-128; s=x.std()
    if s<3: continue
    x/=s
    for cin in (16,32,64,320,640,960,1280,1920,2560):
        L=32*cin
        if 5*L>=W: continue
        r=[np.mean(x[:-k*L]*x[k*L:]) for k in (1,2,3,4)]
        if r[0]>0.04 and r[0]>1.4*r[1] and r[2]>1.2*r[1]:
            hits.append((lo,cin,[round(v,3) for v in r]))
for h in hits: print(h)
print(len(hits),'windows flagged')

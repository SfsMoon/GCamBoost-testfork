#!/usr/bin/env python3
"""Score tiling hypotheses on centaur UNet sections (no ground truth).

Decode a section as groups of Gc output channels x ch-byte input chunks, normalise
each input column, and correlate per-channel |w| between the two input halves. The right
Gc keeps channels consistent. Needs unet.dgc (raw DGC0) and unet_secs.json.
"""
import numpy as np,json,sys
b=np.memmap('unet.dgc',np.uint8,'r'); secs=json.load(open('unet_secs.json'))
def decode(x,O,I,Gc,ch):
    return x.reshape(O//Gc, I//ch, Gc, ch).transpose(0,2,1,3).reshape(O,I)
def score(W):
    a=np.abs(W.astype(np.float32)-128); a=a/(a.mean(0,keepdims=True)+1e-6)   # remove per-input effect
    h=a.shape[1]//2; return np.corrcoef(a[:,:h].mean(1),a[:,h:].mean(1))[0,1]
def run(k,O,I,cut):
    o,s=secs[k][1],secs[k][2]; x=np.array(b[o:o+s])
    if cut=='end': x=x[:O*I]
    elif cut=='start': x=x[len(x)-O*I:]
    out=[]
    for Gc in (8,16,32,64,128):
        for ch in (1,2,4,8,16):
            if O%Gc or I%ch: continue
            out.append((round(score(decode(x,O,I,Gc,ch)),3),Gc,ch))
    out.sort(reverse=True); return out
for k,O,I,cut in [(1,2560,1280,'end'),(13,1280,640,'end'),(19,640,320,'end'),(2,None,None,None)]:
    if O is None: continue
    r=run(k,O,I,cut); print(f'sec{k} O{O} I{I} hdr@{cut}: top',r[:4],' worst',r[-3:])

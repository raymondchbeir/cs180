#!/usr/bin/env python3
"""Record original team's RePaint trajectory without changing the checkout or RNG.
Run using the dennis/inpainting branch, not main. Output is visualization-only.
"""
import argparse, base64, io, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch


def png(a):
    b=io.BytesIO(); Image.fromarray(np.asarray(a,dtype=np.uint8)).save(b,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode('ascii')


def rgb(x):
    return ((x.detach().float().cpu().clamp(-1,1)+1)*127.5).round().byte().permute(1,2,0).numpy()


def instrument(path):
    """Insert observation hooks into the exact source, failing on mismatched versions."""
    source=path.read_text()
    def replace(old,new):
        nonlocal source
        if source.count(old)!=1: raise RuntimeError('Unexpected RePaint source; expected one occurrence of '+old)
        source=source.replace(old,new,1)
    replace('    for kind, a, b in segs:', '    record("initial", tstep(segs[0][1]), x, None, hole*0, None, model.nfe)\n    last_estimate_t = None\n    for kind, a, b in segs:')
    replace('            sigmas.append(round(sigma(ta), 5))','            last_estimate_t = ta\n            record("denoise", tb, x, x0_last, flag if targeted and jumps and hold_until is not None else hole*0, None, model.nfe, estimate_t=ta)\n            sigmas.append(round(sigma(ta), 5))')
    replace('            x = renoise(x, ta, tb, generators)\n            continue','            x = renoise(x, ta, tb, generators)\n            record("jump", tb, x, x0_last, hole, None, model.nfe, estimate_t=last_estimate_t, jump_from=ta)\n            continue')
    replace('        hold_until = a\n','        hold_until = a\n        record("jump", tb, x, x0_last, flag, score, model.nfe, estimate_t=last_estimate_t, jump_from=ta)\n')
    # hook is external to the sampler; no extra evaluations or random draws.
    namespace={"__name__":"recorded_repaint"}
    exec(compile(source,str(path),'exec'),namespace)
    return namespace


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='mps');p.add_argument('--examples',type=int,default=4)
    p.add_argument('--cap',type=int,default=100);p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--mask',choices=['box','strokes','both'],default='both')
    a=p.parse_args(); assert 1<=a.examples<=32 and a.batch_size>0
    repo=a.repo.resolve();sys.path.insert(0,str(repo))
    from common.data import load_split,to_model
    from common.model import load_ddpm,unet_eps_fn
    from common.counting import CountingModel
    from common.rng import make_generators
    from inpaint.masks import box_mask,stroke_mask
    from inpaint.metrics import psnr
    import subprocess
    try: revision=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    except Exception: revision='unversioned archive'
    ns=instrument(repo/'inpaint/repaint.py')
    dev=torch.device(a.device)
    net,_=load_ddpm(dev);model=CountingModel(unet_eps_fn(net))
    images,indices,seeds=load_split('inpaint_test',a.examples)
    examples=[]
    methods=[('Full RePaint','all','oracle'),('Random 25%','random','oracle'),('Seam 25%','signal','seam'),('Oracle 25% (upper bound)','signal','oracle')]
    for kind in (['box','strokes'] if a.mask=='both' else [a.mask]):
        for start in range(0,a.examples,a.batch_size):
            sl=slice(start,min(start+a.batch_size,a.examples));truth=to_model(images[sl],dev)
            ms=np.stack([box_mask() if kind=='box' else stroke_mask('test',int(i)) for i in indices[sl]])
            hole=torch.from_numpy(ms).float()[:,None].to(dev); group=[]
            for i,idx in enumerate(indices[sl]):
                known=images[start+i].copy();known[ms[i]>0]=[45,54,64]
                group.append({'id':f'{kind}-{idx}','label':f'{kind.title()} · CIFAR-10 #{idx}','mask_kind':kind,'index':int(idx),'truth':png(images[start+i]),'input':png(known),'hole':png(ms[i]*255),'methods':[]})
            for label,resample,signal in methods:
                frames=[[] for _ in group]
                def record(event,t,x,guess,flag,score,nfe,estimate_t=None,jump_from=None):
                    for i in range(len(group)):
                        state=rgb(x[i]); clean=None if guess is None else rgb((hole*guess+(1-hole)*truth)[i])
                        f={'event':event,'t':int(t),'nfe':int(nfe[i]),'state':png(state),'clean':None if clean is None else png(clean),'flag':png((flag[i,0].detach().cpu().numpy()>.5).astype(np.uint8)*255)}
                        if estimate_t is not None:f['estimate_t']=int(estimate_t)
                        if jump_from is not None:f['jump_from']=int(jump_from)
                        if score is not None:
                            v=score[i,0].detach().float().cpu().numpy()*ms[i];scale=float(v.max());f['score']=png(np.round(v/max(scale,1e-12)*255).astype(np.uint8))
                        if clean is not None:f['psnr']=float(psnr(clean[None],images[start+i:start+i+1],ms[i:i+1])[0])
                        frames[i].append(f)
                ns['record']=record
                output,traces=ns['run'](model,truth,hole,a.cap,make_generators(seeds[sl]),jump_len=5,jump_n=3,resample=resample,signal=signal,q=.25)
                for i,g in enumerate(group):
                    final=rgb(output[i]);frames[i][-1].update(clean=png(final),psnr=float(psnr(final[None],images[start+i:start+i+1],ms[i:i+1])[0]))
                    g['methods'].append({'label':label,'nfe':traces[i]['nfe'],'frames':frames[i]})
                print(kind,label,'images',start,sl.stop,'NFE',traces[0]['nfe'],flush=True)
            examples.extend(group)
            # Checkpoint after every completed batch.
            a.out.mkdir(parents=True,exist_ok=True)
            obj={'schema':1,'provenance':f'New illustrative runs of Dennis’s original RePaint code ({revision[:12]}), public raw DDPM, cap {a.cap}, jump_len=5, jump_n=3, q=25%. Oracle uses ground truth; not a usable method. No claim to reproduce the later 55% moment-network experiment.','examples':examples}
            payload=json.dumps(obj,separators=(',',':'),allow_nan=False)
            (a.out/'inpainting.json').write_text(payload)
            (a.out/'inpainting-data.js').write_text('window.KWB_INPAINTING = '+payload+';\n')
    print('Wrote',a.out,flush=True)

if __name__=='__main__':main()

#!/usr/bin/env python3
"""Generate actual visualization-only traces from the public raw DDPM checkpoint.
This uses Diffusers' DPM-Solver++ implementation, NOT the team's verified solver.
Run from any directory; the default output is this site's assets/.
"""
import argparse, base64, io, json, random
from pathlib import Path
import numpy as np
from PIL import Image
import torch


def encode(x):
    """Encode one CHW tensor in [-1,1], clipped only for display."""
    a=((x.detach().float().cpu().clamp(-1,1)+1)*127.5).round().to(torch.uint8).permute(1,2,0).numpy()
    b=io.BytesIO(); Image.fromarray(a).save(b,format='PNG'); return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode('ascii')


def write_dataset(examples, provenance, out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    obj={'schema':1,'provenance':provenance,'examples':examples}
    payload=json.dumps(obj,separators=(',',':'),allow_nan=False)
    (out/'trajectories.json').write_text(payload,encoding='utf-8')
    (out/'trajectory-data.js').write_text('window.KWB_TRAJECTORIES = '+payload+';\n',encoding='utf-8')
    print('Wrote',out/'trajectory-data.js', 'and',out/'trajectories.json',flush=True)


@torch.inference_mode()
def main():
    from diffusers import DDPMPipeline, DPMSolverMultistepScheduler
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='google/ddpm-cifar10-32'); p.add_argument('--ema',help='Optional local Diffusers-format EMA pipeline (not arbitrary .pt weights)')
    p.add_argument('--examples',type=int,default=8);p.add_argument('--seed',type=int,default=200000)
    p.add_argument('--calibration',type=int,default=64);p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--device',default='auto');p.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'assets')
    a=p.parse_args(); assert a.examples>0 and a.calibration>=10 and a.batch_size>0
    device=a.device if a.device!='auto' else ('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:',device,flush=True)
    pipe=DDPMPipeline.from_pretrained(a.model);net=pipe.unet.to(device).eval(); config=pipe.scheduler.config
    size=net.config.sample_size; shape=(net.config.in_channels,size,size) if isinstance(size,int) else (net.config.in_channels,*size)
    def sched(steps):
        s=DPMSolverMultistepScheduler.from_config(config,algorithm_type='dpmsolver++',solver_order=2,solver_type='midpoint',use_lu_lambdas=True,final_sigmas_type='zero',lower_order_final=True)
        s.set_timesteps(steps);return s
    def noise(seeds):
        return torch.stack([torch.randn(shape,generator=torch.Generator().manual_seed(int(k))) for k in seeds]).to(device)
    def epsilon(model,x,t):
        return model(x,t.to(x.device)).sample
    def clean(s,x,e,t):
        alpha=s.alphas_cumprod[int(t)].to(x.device,dtype=x.dtype)
        return (x-(1-alpha).sqrt()*e)/alpha.sqrt()
    schedule=sched(20); decision=min(range(1,len(schedule.timesteps)),key=lambda i:abs(int(schedule.timesteps[i])-52)); dt=int(schedule.timesteps[decision]); print('20-step schedule:',schedule.timesteps.tolist(),'decision:',decision+1,'t=',dt,flush=True)
    movements=[]
    for start in range(0,a.calibration,a.batch_size):
        seeds=range(1000000+start,1000000+min(start+a.batch_size,a.calibration)); x=noise(seeds);s=sched(20);prev=None
        for i,t in enumerate(s.timesteps):
            e=epsilon(net,x,t);d=clean(s,x,e,t)
            if i==decision:
                movements.extend((d-prev).square().flatten(1).mean(1).cpu().tolist());break
            prev=d;sout=s.step(e,t,x);x=sout.prev_sample
        print(f'Calibration {len(movements)}/{a.calibration}',flush=True)
    threshold=float(np.quantile(movements,.8)); print('Calibrated movement threshold:',threshold,flush=True)
    def run(model,seed,steps,mode,label):
        frames=[];total=0;rng=random.Random(seed+40000000);attempt=0
        for attempt in range(1,21):
            # Both abandon rules use the same fresh-noise sequence for a given example.
            x=noise([seed if attempt==1 else seed+10000000*attempt]);s=sched(steps);prev=None;rejected=False
            if attempt==1:frames.append({'nfe':0,'t':int(s.timesteps[0]),'attempt':1,'clean':encode(x[0]),'state':encode(x[0]),'event':'Initial noise (no estimate yet)'})
            for i,t in enumerate(s.timesteps):
                e=epsilon(model,x,t);d=clean(s,x,e,t);total+=1
                m=None if prev is None else float((d-prev).square().mean().cpu());event='Fresh noise / new attempt' if i==0 and attempt>1 else ''
                if mode!='none' and i==decision:
                    rejected=(m>threshold) if mode=='movement' else rng.random()<.2
                    event='ABANDON · restart next evaluation' if rejected else 'KEEP · finish trajectory'
                f={'nfe':total,'t':int(t),'attempt':attempt,'clean':encode(d[0]),'state':encode(x[0]),'event':event}
                if m is not None:f['movement']=m
                if mode=='movement' and i==decision:f['threshold']=threshold
                frames.append(f)
                if rejected:break
                prev=d;x=s.step(e,t,x).prev_sample
            if not rejected:
                frames.append({'nfe':total,'t':0,'attempt':attempt,'clean':encode(x[0]),'state':encode(x[0]),'event':'Final solver output'})
                return {'label':label,'description':f'{steps} base steps · {total} actual NFE','frames':frames}
        raise RuntimeError('More than 20 attempts; stopping rather than recording a biased forced acceptance')
    examples=[]
    for seed in range(a.seed,a.seed+a.examples):
        methods=[run(net,seed,20,'none','20-step raw solver'),run(net,seed,24,'none','24-step raw solver'),run(net,seed,20,'movement','Movement-based abandon'),run(net,seed,20,'random','Random abandon')]
        examples.append({'seed':seed,'label':f'Seed {seed}','methods':methods});print('Recorded seed',seed,flush=True)
    if a.ema:
        del net,pipe
        if device=='mps':torch.mps.empty_cache()
        ep=DDPMPipeline.from_pretrained(a.ema); enet=ep.unet.to(device).eval()
        for ex in examples:ex['methods'].append(run(enet,ex['seed'],20,'none','20-step EMA solver'))
    provenance=f'New visualization-only run · {a.model} · Diffusers DPM-Solver++ (2M), log-SNR schedule · decision t={dt}, evaluation {decision+1}/20 · {a.calibration} calibration examples · threshold {threshold:.5g}. These are actual recorded model outputs, not the original paper benchmark runs. No FID estimated from these examples.'
    write_dataset(examples,provenance,a.out)

if __name__=='__main__':main()

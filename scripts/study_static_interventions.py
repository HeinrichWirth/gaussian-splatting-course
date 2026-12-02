"""Isolate clone, split, prune and opacity reset on one trained photograph model."""
import argparse
import copy
from pathlib import Path
import json
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.train_static import load_config,load_data,evaluate,write_json
from static_training import StaticTrainer
from static_training_data import file_hash


def optimizer_summary(trainer):
    result={}
    for name,p in trainer.model.named_parameters():
        state=trainer.optimizer.state.get(p,{})
        if state:
            result[name]=dict(shape=list(p.shape),step=float(state['step']),
                             mean_norm=float(torch.linalg.vector_norm(state['exp_avg'])),
                             second_norm=float(torch.linalg.vector_norm(state['exp_avg_sq'])),
                             zero_moment_rows=torch.nonzero((state['exp_avg'].reshape(len(p),-1)==0).all(1)).flatten().tolist())
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=ROOT/'data/static-training-example/config.json')
    parser.add_argument('--output',type=Path,default=Path('static-training-result/interventions'))
    parser.add_argument('--repair-steps',type=int,default=50)
    args=parser.parse_args()
    if args.repair_steps<1:parser.error('repair steps must be positive')
    options=load_config(args.config);torch.set_num_threads(options['threads']);data=load_data(options)
    source=json.loads(args.checkpoint.read_text())
    if source['identity']['data_fingerprint']!=data.fingerprint:raise ValueError('checkpoint data differ')
    initial=StaticTrainer.from_checkpoint(source['trainer'])
    scores,_=evaluate(initial.model,data.frames)
    avg=(initial.gradient_sum/initial.observation_count.clamp_min(1)).cpu().numpy()
    scales=initial.model.log_scales.detach().exp().amax(1).cpu().numpy()
    small=np.where(scales<=initial.config.density_split_scale)[0]
    large=np.where(scales>initial.config.density_split_scale)[0]
    clone=int(small[np.argmax(avg[small])]) if len(small) else int(np.argmin(scales))
    split=int(large[np.argmax(avg[large])]) if len(large) else int(np.argmax(scales))
    prune=int(initial.model.opacity_logits.detach().argmin())
    results=[]
    for kind in ('none','clone','split','prune','reset'):
        trainer=StaticTrainer.from_checkpoint(source['trainer'])
        trainer.config.density_every=0;trainer.config.reset_opacity_every=0
        before_state=optimizer_summary(trainer)
        if kind=='clone':event=trainer.topology(clone=[clone])
        elif kind=='split':event=trainer.topology(split=[split])
        elif kind=='prune':event=trainer.topology(prune=[prune])
        elif kind=='reset':event=trainer.reset_opacity(.1)
        else:event=dict(kind='none',step=trainer.step_index)
        after_state=optimizer_summary(trainer)
        immediate,_=evaluate(trainer.model,data.frames)
        write_json(args.output/(kind+'-immediate.json'),trainer.scene())
        for _ in range(args.repair_steps):trainer.step(data.frames)
        repaired,_=evaluate(trainer.model,data.frames)
        write_json(args.output/(kind+'-repaired.json'),trainer.scene())
        results.append(dict(kind=kind,event=event,before=scores,immediate=immediate,repaired=repaired,
                            optimizer_before=before_state,optimizer_after=after_state,
                            repair_steps=args.repair_steps,final_step=trainer.step_index,
                            immediate_scene=kind+'-immediate.json',repaired_scene=kind+'-repaired.json'))
        print(kind,'train',immediate['train']['mse'],'->',repaired['train']['mse'],flush=True)
    write_json(args.output/'interventions.json',dict(format='gs-course-static-interventions-v1',
               source_checkpoint_sha256=file_hash(args.checkpoint),data_fingerprint=data.fingerprint,
               source_step=initial.step_index,selection=dict(clone=clone,split=split,prune=prune,
                 rule='maximum train screen gradient in small/large group; minimum opacity for prune; no test score used'),
               cases=results,scope='one intervention, then equal additional updates; automatic topology disabled for all cases'))


if __name__=='__main__':main()

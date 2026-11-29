"""Synthetic device checks for actual frozen source architectures; no experiment fit."""
import gc
import copy
import sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from esa_thesis import transfer_adaptation as t


def main():
    torch.set_num_threads(2); t.history.require_resources()
    inputs=t.read(t.OUTPUT/'inputs.json'); records=[]
    for index in (0,6):
        source=inputs['sources'][index]; t.set_seed(source['job']['seed'])
        path=t.history.SOURCE/source['job']['name']/'model.pt'
        model,_,features,masked=t.load_model(path,'cuda')
        assert not masked
        state=torch.load(path,map_location='cpu',weights_only=False)['model_state_dict']
        opt=t.optimizer_for(model)
        torch.cuda.reset_peak_memory_stats()
        x=torch.randn(t.BATCH,len(features),t.config.SEQ_LEN,1,device='cuda')
        losses=[t.adaptation_step(model,opt,x)]
        resume=dict(model=copy.deepcopy(model.state_dict()),optimizer=copy.deepcopy(opt.state_dict()),rng=t.capture_rng())
        losses.append(t.adaptation_step(model,opt,x))
        recovered,_,_,_=t.load_model(path,'cuda');resume_opt=t.optimizer_for(recovered)
        recovered.load_state_dict(resume['model']);resume_opt.load_state_dict(resume['optimizer'])
        t.restore_rng(resume['rng'])
        assert losses[1]==t.adaptation_step(recovered,resume_opt,x)
        for name,value in model.state_dict().items():assert torch.equal(value,recovered.state_dict()[name]),name
        changed=t.verify_frozen_state(model,state,True)
        assert set(changed)==set(t.TRAINABLE) and np.isfinite(losses).all()
        model.eval()
        with torch.no_grad():
            out=model(x.contiguous())
            assert out.shape==x.shape and torch.isfinite(out).all()
        rec=dict(source=source['job']['name'],channels=len(features),batch=t.BATCH,
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(),losses=losses,
                 trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                 total_parameters=sum(p.numel() for p in model.parameters()),changed_tensors=changed,
                 frozen_tensors_bitwise_equal=True,gpu_resume_step_bitwise_equal=True)
        records.append(rec);print(rec,flush=True)
        del model,opt,x,out,state,resume,recovered,resume_opt;gc.collect();torch.cuda.empty_cache()
    t.seal(t.OUTPUT/'gpu-preflight.json',dict(passed=True,source_sha256=t.source_hashes(),
           gpu=torch.cuda.get_device_name(0),checks=records,synthetic_only=True,assessment_used=False))


if __name__=='__main__':main()

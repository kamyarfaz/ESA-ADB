"""Actual-device synthetic forward/backward/resume checks for every study shape."""
import copy
import gc
import sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from esa_thesis import pca_transfer_study as s


def main():
    torch.set_num_threads(2);s.require_resources();records=[]
    before=s.runtime()
    for panel,masked in (('base',False),('base',True),('expanded',False)):
        for arm in ('control','pca'):
            s.set_seed(42);fit=s.projection(panel);op=s.ProjectionOperator(fit,arm,'cuda')
            model=(s.MaskedAE(op.width) if masked else s.MultivariateAE(op.width)).to('cuda')
            opt,_=s.make_optimizer(model,20 if masked else 40)
            x=torch.randn(s.BATCH,len(fit.source_features),s.config.SEQ_LEN,1,device='cuda')
            torch.cuda.reset_peak_memory_stats()
            def step(m,o):
                m.train();o.zero_grad(set_to_none=True)
                loss=s.training_loss(m,x,op,masked,0);loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(m.parameters(),s.config.GRAD_CLIP)
                assert torch.isfinite(loss) and torch.isfinite(norm)
                o.step();return float(loss)
            first=step(model,opt)
            saved=dict(model=copy.deepcopy(model.state_dict()),optimizer=copy.deepcopy(opt.state_dict()),rng=s.capture_rng())
            expected=step(model,opt)
            restored=(s.MaskedAE(op.width) if masked else s.MultivariateAE(op.width)).to('cuda')
            ropt,_=s.make_optimizer(restored,20 if masked else 40)
            restored.load_state_dict(saved['model']);ropt.load_state_dict(saved['optimizer']);s.restore_rng(saved['rng'])
            assert step(restored,ropt)==expected
            for name,value in model.state_dict().items():assert torch.equal(value,restored.state_dict()[name]),name
            model.eval()
            with torch.no_grad():
                out=model(op.encode(x),0) if masked else model(op.encode(x))
                original=op.decode(out)
                assert original.shape==x.shape and torch.isfinite(original).all()
            records.append(dict(panel=panel,arm=arm,masked=masked,width=op.width,batch=s.BATCH,
                losses=[first,expected],resume_bitwise_equal=True,peak_allocated_bytes=torch.cuda.max_memory_allocated()))
            print(records[-1],flush=True)
            del model,opt,x,saved,restored,ropt,out,original,op
            gc.collect();torch.cuda.empty_cache()
    assert before==s.runtime(), 'Runtime inventory changes after AdamW'
    s.seal(s.OUTPUT/'preflight.json',dict(passed=True,checks=records,runtime=s.runtime(),
          source_sha256=s.source_hashes(),preparation_sha256=s.digest(s.OUTPUT/'preparation.json'),
          synthetic_only=True,assessment_used=False))


if __name__=='__main__':main()

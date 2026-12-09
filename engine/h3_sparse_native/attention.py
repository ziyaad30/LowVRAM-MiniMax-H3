"""H3 sparse attention using Zironic/H3-Optimizations native Kitchen INT8 kernels."""
from __future__ import annotations
import math
import torch
from . import int8_attention as native

def _mean_pool(x,tile):
    n=x.shape[-2];full,rem=divmod(n,tile);parts=[]
    if full:parts.append(x[...,:full*tile,:].reshape(*x.shape[:-2],full,tile,x.shape[-1]).mean(-2))
    if rem:parts.append(x[...,full*tile:,:].mean(-2,keepdim=True))
    return parts[0] if len(parts)==1 else torch.cat(parts,-2)

def _route(q,k,video_start,budget):
    b,h,s,d=q.shape;qt,kt=64,32
    nq,nk=math.ceil(s/qt),math.ceil(s/kt)
    q0,k0=math.ceil(video_start/qt),math.ceil(video_start/kt)
    pvq,pvk=nq-q0,nk-k0
    idx=torch.zeros((b,h,nq,nk),device=q.device,dtype=torch.int32)
    dense=torch.arange(nk,device=q.device,dtype=torch.int32)
    delta=torch.cat((dense[:1],dense[1:]-dense[:-1]))
    idx.copy_(delta.view(1,1,1,-1))
    counts=torch.full((b,h,nq),nk,device=q.device,dtype=torch.int32)
    if pvq<=0 or pvk<=1 or budget>=1:
        return native.BlockSparseRoute(idx.contiguous(),counts.contiguous(),qt,kt,"delta")
    keep=max(1,min(pvk,math.ceil(budget*pvk)))
    qs,ks=_mean_pool(q,qt),_mean_pool(k,kt)
    score=torch.matmul(qs[:,:,q0:,:],ks[:,:,k0:,:].transpose(-1,-2))
    selected=torch.topk(score,keep,dim=-1).indices.to(torch.int32).sort(-1).values+k0
    context=delta[:k0].view(1,1,1,-1).expand(b,h,pvq,-1)
    prev=k0-1 if k0 else 0
    sd=torch.cat((selected[...,:1]-prev,selected[...,1:]-selected[...,:-1]),-1)
    rows=torch.cat((context,sd),-1)
    idx[:,:,q0:,:rows.shape[-1]]=rows
    counts[:,:,q0:]=k0+keep
    return native.BlockSparseRoute(idx.contiguous(),counts.contiguous(),qt,kt,"delta")

@torch.inference_mode()
def sparse_video_attention(q,k,v,*,video_start,video_budget):
    if q.ndim!=3 or q.shape!=k.shape or q.shape!=v.shape or q.shape[-1]!=128 or q.device.type!="cuda":
        raise RuntimeError("Sparse Kitchen expects matching CUDA H3 [tokens,56,128] Q/K/V.")
    qh=q.permute(1,0,2).unsqueeze(0).contiguous()
    kh=k.permute(1,0,2).unsqueeze(0).contiguous()
    vh=v.permute(1,0,2).unsqueeze(0).contiguous()
    carrier=native.prequantize_int8_attention(qh,kh,vh,cta_k=64)
    route=_route(qh,kh,int(video_start),float(video_budget))
    out=native.block_sparse_int8_attention_from_prequantized(carrier,route,output_layout=native.OUTPUT_NHD,validate_geometry=False)[0]
    out=out.permute(1,0,2).to(q.dtype).contiguous()
    if out.shape!=q.shape or not bool(torch.isfinite(out).all().item()):raise RuntimeError("Sparse Kitchen returned invalid output.")
    return out

@torch.inference_mode()
def smoke_test():
    if not torch.cuda.is_available():raise RuntimeError("CUDA is required.")
    cap=tuple(torch.cuda.get_device_capability(0))
    if cap<(7,5):raise RuntimeError(f"Kitchen sparse attention requires SM75+; found {cap}.")
    from . import loader
    lib=loader.load()
    if int(lib.h3_int8_abi_version())!=4:raise RuntimeError("Unexpected Kitchen DLL ABI.")
    q=torch.randn((128,56,128),device="cuda",dtype=torch.float32)
    k=torch.randn_like(q);v=torch.randn_like(q)
    out=sparse_video_attention(q,k,v,video_start=0,video_budget=.5)
    torch.cuda.synchronize()
    ok=bool(torch.isfinite(out).all().item())
    del q,k,v,out
    torch.cuda.empty_cache()
    if not ok:raise RuntimeError("Sparse Kitchen smoke test returned NaN/Inf.")
    return {"passed":True,"backend":"Kitchen INT8 sparse 64Q x 32KV","capability":list(cap)}

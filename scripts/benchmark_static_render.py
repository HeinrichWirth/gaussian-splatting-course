"""Compare the same static-scene forward/backward on CPU, CUDA or Intel XPU.

The device is explicit; an unavailable GPU is an error, never a CPU fallback.
This benchmarks readable PyTorch renderers, not a fused production rasterizer.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import time
import warnings

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from render_scene import manual_scene, validate_scene
from static_training import GaussianModel, render
from static_losses import image_loss


def example_scene():
    scene=manual_scene()
    scene['image_size_px']=[64,48]
    scene['camera']['intrinsics']=[64,64,31.5,23.5]
    original=copy.deepcopy(scene['splats'][0]);scene['splats']=[]
    for i in range(64):
        row=copy.deepcopy(original)
        row.update(id=f'layer-{i}',center=[.4*math.sin(i),.3*math.cos(i),4+i*.03],
                   scales=[.35,.25,.15],rotation_wxyz=[math.cos(.15),0,0,math.sin(.15)],
                   opacity=.2,color_linear=[.25+.4*(i%3)/2,.2+.5*(i%5)/4,.15+.5*(i%7)/6])
        coefficients=np.zeros((4,3));coefficients[0]=(np.array(row['color_linear'])-.5)*math.sqrt(4*math.pi)
        coefficients[1]=[.04,-.02,.01];coefficients[2]=[.02,.03,-.01];coefficients[3]=[-.03,.02,.04]
        row['sh_coefficients']=coefficients.tolist();scene['splats'].append(row)
    return validate_scene(scene)


def digest(value):
    payload=json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def synchronize(device):
    if device.type!='cpu':getattr(torch,device.type).synchronize(device)


def device_info(device):
    if device.type=='cpu':
        return dict(type='cpu',name=platform.processor() or platform.machine(),available=True)
    module=getattr(torch,device.type,None)
    available=bool(module and module.is_available())
    result=dict(type=device.type,index=device.index or 0,available=available)
    if available:result['name']=module.get_device_name(device)
    return result


def process_memory():
    """Process counters, not a tensor-allocation or per-kernel peak."""
    if sys.platform in ('linux','darwin'):
        import resource
        peak=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*(1 if sys.platform=='darwin' else 1024)
        current=None
        if sys.platform=='linux':
            current=int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
        return dict(working_set_bytes=current,process_lifetime_peak_working_set_bytes=peak)
    if sys.platform!='win32':return None
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(name,ctypes.c_size_t) for name in (
            'PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
            'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage','PrivateUsage')]
    current=ctypes.windll.kernel32.GetCurrentProcess
    current.restype=wintypes.HANDLE
    counters=Counters();counters.cb=ctypes.sizeof(counters)
    get_info=ctypes.windll.psapi.GetProcessMemoryInfo
    get_info.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
    get_info.restype=wintypes.BOOL
    if not get_info(current(),ctypes.byref(counters),counters.cb):return None
    return dict(working_set_bytes=int(counters.WorkingSetSize),process_lifetime_peak_working_set_bytes=int(counters.PeakWorkingSetSize),private_bytes=int(counters.PrivateUsage))


def calculate(scene,target,dtype,device,options,sh_degree):
    model=GaussianModel.from_scene(scene,sh_degree=sh_degree,dtype=dtype,device=device)
    target_tensor=torch.as_tensor(target,dtype=dtype,device=device)
    result=render(model,**options);loss=image_loss(result.image,target_tensor)
    loss.backward();synchronize(device)
    gradients={name:(None if p.grad is None else p.grad.detach().cpu().numpy().copy()) for name,p in model.named_parameters()}
    return dict(image=result.image.detach().cpu().numpy().copy(),loss=float(loss.detach().cpu()),gradients=gradients,work=result.work)


def differences(candidate,reference):
    delta=candidate['image']-reference['image']
    gradients={}
    for name,ref in reference['gradients'].items():
        value=candidate['gradients'][name]
        if ref is None or value is None:
            gradients[name]=dict(active=False,same_active_branch=(ref is None)==(value is None))
        else:
            gap=value-ref;norm=float(np.linalg.norm(ref))
            gradients[name]=dict(active=True,reference_norm=norm,candidate_norm=float(np.linalg.norm(value)),
                max_absolute_error=float(np.max(abs(gap))) if gap.size else 0.,
                l2_error=float(np.linalg.norm(gap)),relative_l2_error=float(np.linalg.norm(gap)/norm) if norm>1e-30 else None)
    return dict(max_rgb_error=float(np.max(abs(delta))),rgb_rmse=float(np.sqrt(np.mean(delta**2))),
                loss_difference=candidate['loss']-reference['loss'],gradients=gradients)


def benchmark(scene,device='cpu',dtype='float32',backend='dense',tile_size=8,support_sigma=3.,early_threshold=.001,sh_degree=1,repeats=5,warmup=2):
    device=torch.device(device);info=device_info(device)
    if not info['available']:raise RuntimeError(f"Requested {device.type} is unavailable in torch {torch.__version__}; no fallback was used")
    if not scene['splats']:raise ValueError('benchmark scene requires at least one splat')
    tensor_dtype=getattr(torch,dtype);options=dict(backend=backend,tile_size=tile_size,support_sigma=support_sigma,early_threshold=early_threshold)
    # A deterministic target differs from the input in exactly one center.
    target_scene=copy.deepcopy(scene);target_scene['splats'][0]['center'][0]+=.1
    with torch.no_grad():
        target=render(GaussianModel.from_scene(target_scene,sh_degree=sh_degree,dtype=torch.float64)).image.numpy()
    full=calculate(scene,target,torch.float64,torch.device('cpu'),dict(backend='dense'),sh_degree)
    cpu_same=calculate(scene,target,tensor_dtype,torch.device('cpu'),options,sh_degree)
    candidate=calculate(scene,target,tensor_dtype,device,options,sh_degree)
    model=GaussianModel.from_scene(scene,sh_degree=sh_degree,dtype=tensor_dtype,device=device)
    target_tensor=torch.as_tensor(target,dtype=tensor_dtype,device=device)
    def iteration():
        model.zero_grad(set_to_none=True);synchronize(device)
        started=time.perf_counter();result=render(model,**options);synchronize(device)
        forward_end=time.perf_counter();loss=image_loss(result.image,target_tensor);loss.backward();synchronize(device)
        finished=time.perf_counter()
        return forward_end-started,finished-forward_end,finished-started
    for _ in range(warmup):iteration()
    module=getattr(torch,device.type,None) if device.type!='cpu' else None
    if module:module.reset_peak_memory_stats(device)
    before=process_memory();times=[iteration() for _ in range(repeats)];after=process_memory()
    memory=dict(parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),
                gradient_bytes=sum(p.grad.numel()*p.grad.element_size() for p in model.parameters() if p.grad is not None),
                image_bytes=scene['image_size_px'][0]*scene['image_size_px'][1]*3*torch.empty((),dtype=tensor_dtype).element_size(),
                process_before=before,process_after=after,
                note='Process counters include the interpreter, reference checks and caches; GPU allocated peak includes persistent model and target. These are different memory scopes.')
    if module:
        memory.update(gpu_max_allocated_bytes=int(module.max_memory_allocated(device)),gpu_max_reserved_bytes=int(module.max_memory_reserved(device)))
    timing={name:dict(mean_seconds=statistics.mean(values),median_seconds=statistics.median(values),min_seconds=min(values),max_seconds=max(values),samples_seconds=list(values)) for name,values in zip(('forward','loss_and_backward','total'),zip(*times))}
    code={name:hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for name in ('static_training.py','static_losses.py','scripts/benchmark_static_render.py')}
    return dict(format='gs-course-render-benchmark-v1',status='completed',device=info,torch_version=torch.__version__,
        python_version=platform.python_version(),platform=platform.platform(),dtype=dtype,threads=torch.get_num_threads(),
        scene_sha256=digest(scene),target_scene_sha256=digest(target_scene),target_rule='first world center x += 0.1; dense CPU float64 reference',
        scene=scene,sh_degree=sh_degree,render_options=options,repeats=repeats,warmup=warmup,
        against_cpu_float64_dense=differences(candidate,full),against_same_dtype_cpu_backend=differences(candidate,cpu_same),
        cpu_same_backend_against_dense=differences(cpu_same,full),loss=candidate['loss'],work=candidate['work'],
        timing=timing,memory=memory,source_sha256=code,source_hash_normalization='CRLF-to-LF',
        limitation='Readable PyTorch renderer; this is not a fused CUDA or XPU rasterizer benchmark. Branch decisions are discrete.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene',type=Path,help='gs-course-render-v1 JSON; omitted uses the published deterministic fixture')
    parser.add_argument('--device',choices=('cpu','cuda','xpu'),default='cpu')
    parser.add_argument('--dtype',choices=('float32','float64'),default='float32')
    parser.add_argument('--backend',choices=('dense','tiled'),default='dense')
    parser.add_argument('--tile-size',type=int,default=8)
    parser.add_argument('--support-sigma',type=float,default=3.)
    parser.add_argument('--full-support',action='store_true',help='Keep all Gaussian tails')
    parser.add_argument('--early-threshold',type=float,default=.001)
    parser.add_argument('--sh-degree',type=int,choices=(-1,0,1,2,3),default=1)
    parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--warmup',type=int,default=2)
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.repeats<1 or args.warmup<0 or args.threads<1:parser.error('repeats/threads must be positive; warmup must be nonnegative')
    torch.set_num_threads(args.threads)
    scene=validate_scene(json.loads(args.scene.read_text(encoding='utf-8'))) if args.scene else example_scene()
    try:
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter('always')
            result=benchmark(scene,device=args.device,dtype=args.dtype,backend=args.backend,tile_size=args.tile_size,
                support_sigma=None if args.full_support else args.support_sigma,early_threshold=args.early_threshold,
                sh_degree=args.sh_degree,repeats=args.repeats,warmup=args.warmup)
        result['runtime_warnings']=list(dict.fromkeys(str(item.message) for item in notices))
    except (RuntimeError,ValueError) as error:
        result=dict(format='gs-course-render-benchmark-v1',status='failed',device=args.device,error=str(error),no_fallback=True)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
        print(str(error),file=sys.stderr);return 2
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=result['status'],device=result['device'],max_rgb_error=result['against_cpu_float64_dense']['max_rgb_error'],median_total_seconds=result['timing']['total']['median_seconds'],output=str(args.output)),ensure_ascii=False))
    return 0


if __name__=='__main__':raise SystemExit(main())

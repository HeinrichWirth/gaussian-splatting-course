"""Inspectable image gradients and scalar Adam arithmetic for L01–L03.

The flat experiment uses linear RGB, integer pixel centers and x-right/y-down.
It deliberately fixes the order and angles; the 3D trainer removes that limit.
"""
from __future__ import annotations

import copy
import json
import math
import numpy as np
from render_foundations import validate_flat_scene, flat_scene_image


def _rng(seed):
    state = int(seed) & 0xffffffff or 1
    def sample():
        nonlocal state
        state ^= (state << 13) & 0xffffffff
        state ^= state >> 17
        state ^= (state << 5) & 0xffffffff
        state &= 0xffffffff
        return state / 4294967296
    return sample


def flat_target(size=24):
    """One fixed synthetic linear-light image, sampled at integer centers."""
    if int(size) != size or not 8 <= size <= 128:
        raise ValueError("size must be an integer in [8,128]")
    y, x = np.mgrid[:size, :size] / (size - 1)
    image = np.ones((size, size, 3))
    image[(x-.30)**2+(y-.35)**2 < .20**2] = [.75,.08,.03]
    image[(x>.51)&(x<.87)&(y>.48)&(y<.82)] = [.04,.18,.65]
    return image


def flat_initial(target, count=16, placement="grid", seed=7):
    image = np.asarray(target, dtype=float)
    if image.ndim != 3 or image.shape[2] != 3 or not np.isfinite(image).all() or np.any((image<0)|(image>1)):
        raise ValueError("target must be a finite H by W by 3 linear RGB image")
    if int(count) != count or not 1 <= count <= 64:
        raise ValueError("count must be an integer in [1,64]")
    h,w=image.shape[:2]; side=math.ceil(math.sqrt(count)); random=_rng(seed)
    if placement not in ("grid","random","center"):
        raise ValueError("placement must be grid, random or center")
    layers=[]
    for i in range(count):
        if placement=="grid": x,y=(i%side+.5)*w/side-.5,(i//side+.5)*h/side-.5
        elif placement=="random": x,y=random()*(w-1),random()*(h-1)
        else: x,y=(w-1)/2+(random()-.5)*2,(h-1)/2+(random()-.5)*2
        ix,iy=int(math.floor(x+.5)),int(math.floor(y+.5))
        color=(.8*image[min(h-1,max(0,iy)),min(w-1,max(0,ix))]+.1).tolist()
        layers.append(dict(name=f"splat-{i+1}",center_px=[x,y],scales_px=[w/(2*side),h/(2*side)],
                           angle_deg=0,color_linear=color,opacity=.65))
    return dict(format="gs-course-flat-linear-v1",size_px=[w,h],background_linear=[1,1,1],layers=layers)


def flat_loss_gradient(scene, target):
    """Exact reverse pass, with one loss mean over all H*W*3 samples."""
    scene=validate_flat_scene(scene)
    if any(s["angle_deg"] != 0 for s in scene["layers"]):
        raise ValueError("the L01 trainer fixes all angles at zero")
    w,h=scene["size_px"]; target=np.asarray(target,dtype=float)
    if target.shape!=(h,w,3) or not np.isfinite(target).all() or np.any((target<0)|(target>1)):
        raise ValueError("target size/range does not match the scene")
    yy,xx=np.mgrid[:h,:w]; trans=np.ones((h,w)); image=np.zeros((h,w,3)); cached=[]
    for s in scene["layers"]:
        dx,dy=xx-s["center_px"][0],yy-s["center_px"][1]; sx,sy=s["scales_px"]
        g=np.exp(-.5*((dx/sx)**2+(dy/sy)**2)); a=s["opacity"]*g
        cached.append((dx,dy,g,a,trans.copy()))
        image+=(trans*a)[...,None]*s["color_linear"]; trans*=1-a
    image+=trans[...,None]*scene["background_linear"]
    residual=image-target; adjoint=2*residual/(h*w*3); gradients=[]
    behind=np.broadcast_to(scene["background_linear"],(h,w,3)).copy()
    for s,(dx,dy,g,a,before) in zip(scene["layers"][::-1],cached[::-1]):
        color=np.asarray(s["color_linear"]); sx,sy=s["scales_px"]
        da=np.sum(adjoint*(before[...,None]*(color-behind)),axis=-1)
        gradients.append(dict(center_px=[float(np.sum(da*a*dx/sx**2)),float(np.sum(da*a*dy/sy**2))],
                              scales_px=[float(np.sum(da*a*dx**2/sx**3)),float(np.sum(da*a*dy**2/sy**3))],
                              opacity=float(np.sum(da*g)),color_linear=np.sum(adjoint*(before*a)[...,None],axis=(0,1)).tolist()))
        behind=a[...,None]*color+(1-a)[...,None]*behind
    return dict(loss=float(np.mean(residual**2)),image=image,gradients=gradients[::-1])


def flat_step(scene, target, rate=1.):
    """Projected SGD. Rates retain their different pixel/color units explicitly."""
    if not math.isfinite(rate) or not 0<=rate<=20: raise ValueError("rate must lie in [0,20]")
    result=flat_loss_gradient(scene,target); next_scene=copy.deepcopy(scene); w,h=scene["size_px"]
    for s,g in zip(next_scene["layers"],result["gradients"]):
        for name,base,low,high in [("center_px",20,-max(w,h),2*max(w,h)),("scales_px",5,.25,max(w,h)),("color_linear",3,0,1)]:
            s[name]=np.clip(np.asarray(s[name])-rate*base*np.asarray(g[name]),low,high).tolist()
        s["opacity"]=float(np.clip(s["opacity"]-rate*3*g["opacity"],0,1))
    return next_scene


def flat_fit(target=None,count=16,steps=150,placement="grid",rate=1,seed=7):
    target=flat_target() if target is None else np.asarray(target,dtype=float)
    if int(steps)!=steps or not 0<=steps<=5000: raise ValueError("steps must be integer in [0,5000]")
    scene=flat_initial(target,count,placement,seed); history=[]
    for step in range(steps+1):
        if step%10==0 or step==steps: history.append(dict(step=step,loss=flat_loss_gradient(scene,target)["loss"]))
        if step<steps: scene=flat_step(scene,target,rate)
    return dict(scene=scene,image=flat_scene_image(scene),history=history)


def one_pixel_chain(center=0., position=1., scale=1., opacity=.5, color=.2, background=1., target=.6):
    """One grayscale channel: derivative through footprint and alpha blending."""
    if scale<=0 or not np.isfinite([center,position,scale,opacity,color,background,target]).all(): raise ValueError("finite values and positive scale required")
    d=position-center; weight=math.exp(-.5*(d/scale)**2); alpha=opacity*weight
    prediction=alpha*color+(1-alpha)*background; residual=prediction-target; loss=residual**2
    factors=[2*residual,color-background,opacity,weight,d/scale**2]
    return dict(displacement=d,weight=weight,alpha=alpha,prediction=prediction,residual=residual,loss=loss,
                gradient_center=float(np.prod(factors)),factors=factors)


def parameter_trace(log_scale=math.log(.5), logit_opacity=0., raw_quaternion=(2.,0.,0.,1.)):
    from render_geometry import covariance_from_scale_rotation
    u=np.asarray(raw_quaternion,dtype=float)
    if u.shape!=(4,) or not np.isfinite(u).all() or np.linalg.norm(u)<1e-12: raise ValueError("nonzero finite quaternion required")
    if not math.isfinite(log_scale) or not math.isfinite(logit_opacity): raise ValueError("finite raw parameters required")
    scale=math.exp(log_scale); opacity=1/(1+math.exp(-logit_opacity)); norm=float(np.linalg.norm(u)); q=u/norm
    jac=(np.eye(4)-np.outer(q,q))/norm
    return dict(scale=scale,opacity=opacity,scale_derivative=scale,opacity_derivative=opacity*(1-opacity),
                quaternion=q.tolist(),quaternion_norm=norm,normalization_jacobian=jac.tolist(),
                covariance=covariance_from_scale_rotation([scale,.25,.15],q).tolist())


def parameter_scene(values=None, camera_x=0.):
    from render_scene import manual_scene
    p=dict(center_x=.15,depth=4.,log_scale=math.log(.6),logit_opacity=math.log(.6/.4),quaternion_z=1.,ray_scale=1.)
    if values: p.update(values)
    trace=parameter_trace(p["log_scale"],p["logit_opacity"],[2,0,0,p["quaternion_z"]]); k=p["ray_scale"]
    s=manual_scene();s["image_size_px"]=[17,13];s["camera"]["intrinsics"]=[16,16,8,6];s["camera"]["center"]=[camera_x,0,0]
    s["splats"]=[dict(id="shared",center=[p["center_x"]*k,0,p["depth"]*k],scales=[trace["scale"]*k,.25*k,.15*k],
                       rotation_wxyz=trace["quaternion"],opacity=trace["opacity"],color_linear=[.7,.1,.2])]
    return s


def parameter_loss(values=None, cameras=(0.,.8)):
    from render_scene import render_image
    errors=[]
    for c in cameras:
        image=render_image(parameter_scene(values,c))["linear"]
        target=render_image(parameter_scene(None,c))["linear"]
        errors.append(float(np.mean((image-target)**2)))
    return dict(per_camera=errors,mean=float(np.mean(errors)))


def shape_backward_example(kind="scale"):
    """A fully expanded one-pixel shape derivative, independent of autograd.

    The point is one pixel right of a splat on the optical axis. `scale` means
    raw log(s_x); `depth` changes J even though the projected center is fixed;
    `rotation` changes raw quaternion u_z at u=(2,0,0,1).
    """
    if kind not in ("scale","depth","rotation"):
        raise ValueError("kind must be scale, depth or rotation")
    from render_scene import manual_scene
    scene=manual_scene(); scene["splats"]=scene["splats"][:1]
    splat=scene["splats"][0];splat["color_linear"]=[.2,.2,.2]
    if kind=="rotation":
        splat["scales"]=[.5,.25,.15];splat["rotation_wxyz"]=[2,0,0,1]
        raw=np.array([2.,0.,0.,1.]);norm=np.linalg.norm(raw);qw,qx,qy,qz=raw/norm
        Jq=(np.eye(4)-np.outer(raw/norm,raw/norm))/norm
        dqw,dqz=Jq[0,3],Jq[3,3]
        R=np.array([[1-2*qz*qz,-2*qw*qz],[2*qw*qz,1-2*qz*qz]])
        dR=np.array([[-4*qz*dqz,-2*(dqw*qz+qw*dqz)],
                     [2*(dqw*qz+qw*dqz),-4*qz*dqz]])
        D=np.diag([1.,.25]);S=R@D@R.T
        first=dR@D@R.T;dS=first+first.T
        group,index,value="quaternions",[0,3],1.
        extra=dict(raw_quaternion=raw.tolist(),quaternion=(raw/norm).tolist(),
                   quaternion_derivative=Jq[:,3].tolist(),R=R.tolist(),dR=dR.tolist(),
                   rotated_first_term=first.tolist())
    else:
        S=np.eye(2);dS=np.diag([2.,0.]) if kind=="scale" else -.5*np.eye(2)
        group,index,value=("log_scales",[0,0],math.log(.5)) if kind=="scale" else ("centers",[0,2],4.)
        extra={}
    Q=np.linalg.inv(S);dQ=-Q@dS@Q;offset=np.array([1.,0.])
    rho=float(offset@Q@offset);drho=float(offset@dQ@offset)
    G=math.exp(-rho/2);alpha=.5*G;color=alpha*.2+(1-alpha);residual=color-.6
    dL_drho=2*residual*(.2-1)*.5*(-.5)*G
    return dict(kind=kind,scene=scene,group=group,index=index,raw_value=value,
                S=S.tolist(),Q=Q.tolist(),dS=dS.tolist(),dQ=dQ.tolist(),rho=rho,
                d_rho=drho,weight=G,alpha=alpha,color=color,residual=residual,
                loss=residual**2,dL_drho=dL_drho,gradient=dL_drho*drho,**extra)


def adam_step(state, gradient, rate=.1, beta1=.9, beta2=.999, epsilon=1e-8):
    """One original Adam step (no weight decay), returning every intermediate."""
    if not np.isfinite([gradient,rate,beta1,beta2,epsilon,*[state[k] for k in ("parameter","m","v","step")]]).all(): raise ValueError("finite Adam inputs required")
    if not 0<=beta1<1 or not 0<=beta2<1 or rate<0 or epsilon<=0 or state["v"]<0 or int(state["step"])!=state["step"] or state["step"]<0: raise ValueError("invalid Adam input range")
    t=int(state["step"])+1; m=beta1*state["m"]+(1-beta1)*gradient; v=beta2*state["v"]+(1-beta2)*gradient**2
    cm,cv=1-beta1**t,1-beta2**t; mh,vh=m/cm,v/cv; denominator=math.sqrt(vh)+epsilon; update=rate*mh/denominator
    return dict(parameter=state["parameter"]-update,m=m,v=v,step=t,gradient=gradient,rate=rate,
                m_correction=cm,v_correction=cv,m_hat=mh,v_hat=vh,denominator=denominator,update=update)


def adam_checkpoint(state,target=1.,initial_rate=.1,decay=.95,beta1=.9,beta2=.999,epsilon=1e-8):
    return dict(format="gs-course-scalar-adam-v1",state={k:state[k] for k in ("parameter","m","v","step")},
                target=target,initial_rate=initial_rate,decay=decay,beta1=beta1,beta2=beta2,epsilon=epsilon)


def continue_adam(checkpoint,steps=1):
    """Optimize (parameter-target)^2/2; schedule uses the saved global step."""
    c=copy.deepcopy(checkpoint)
    if c.get("format")!="gs-course-scalar-adam-v1" or int(steps)!=steps or not 0<=steps<=10000: raise ValueError("invalid checkpoint or step count")
    for k in ("target","initial_rate","decay","beta1","beta2","epsilon"):
        if not isinstance(c.get(k),(int,float)) or not math.isfinite(c[k]): raise ValueError("invalid checkpoint settings")
    if not 0<c["decay"]<=1: raise ValueError("decay must lie in (0,1]")
    history=[]
    for _ in range(steps):
        s=c["state"]; row=adam_step(s,s["parameter"]-c["target"],c["initial_rate"]*c["decay"]**s["step"],c["beta1"],c["beta2"],c["epsilon"])
        c["state"]={k:row[k] for k in ("parameter","m","v","step")}; history.append(row)
    return c,history

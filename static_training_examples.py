"""Small, inspectable experiments for learning-04 through learning-06.

These one-dimensional topology and screen-space raster examples isolate a
mechanism. The full three-dimensional trainer lives in static_training.py.
"""
import copy
import math
import numpy as np


def loss_trace(prediction, target, weights=None):
    """One-channel SSIM window and derivatives of all three losses.

    Intensities use linear RGB's unit interval. SSIM uses population moments,
    C1=.01**2, C2=.03**2. Its derivative is with respect to prediction samples.
    L1/MSE always average samples uniformly; SSIM uses normalized window weights.
    """
    a, b = np.asarray(prediction, float), np.asarray(target, float)
    if a.ndim != 1 or not len(a) or a.shape != b.shape or not np.isfinite([a, b]).all():
        raise ValueError("matching nonempty finite one-dimensional windows required")
    w = np.ones(len(a)) if weights is None else np.asarray(weights, float)
    if w.shape != a.shape or not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("nonnegative finite weights with positive sum required")
    w = w / w.sum()
    ma, mb = float(w @ a), float(w @ b)
    va, vb = float(w @ ((a - ma) ** 2)), float(w @ ((b - mb) ** 2))
    cov = float(w @ ((a - ma) * (b - mb)))
    A, B = 2 * ma * mb + .0001, 2 * cov + .0009
    C, D = ma * ma + mb * mb + .0001, va + vb + .0009
    score = A * B / (C * D)
    dA, dB, dC, dD = 2*w*mb, 2*w*(b-mb), 2*w*ma, 2*w*(a-ma)
    ds = (dA * B + A * dB) / (C * D) - score * (dC / C + dD / D)
    difference = a-b
    return dict(mean_prediction=ma, mean_target=mb, variance_prediction=va,
                variance_target=vb, covariance=cov, A=A, B=B, C=C, D=D,
                weights=w, ssim=score, ssim_gradient=ds,
                l1=float(np.mean(abs(difference))), mse=float(np.mean(difference**2)),
                l1_gradient=np.sign(difference)/len(a), mse_gradient=2*difference/len(a))


def density_scene():
    return [dict(id="broad", x=0., scale=1.4, opacity=.6, m=.04, v=.003),
            dict(id="small", x=-2., scale=.3, opacity=.35, m=-.02, v=.001),
            dict(id="weak", x=2., scale=.5, opacity=.003, m=.01, v=.0005)]


def density_change(splats, operation="none", index=0):
    """Match the course trainer's deterministic topology policy for a 1D slice.

    Only center moments are shown; each parameter group has its own rows in the
    real optimizer. The scalar global Adam step is 20 before and after mutation.
    """
    result = copy.deepcopy(splats)
    if operation == "none":
        return result
    if not 0 <= index < len(result):
        raise ValueError("selected splat is missing")
    parent = result[index]
    if operation == "clone":
        child = dict(parent, id=parent["id"]+"-clone", m=0., v=0.)
        result.append(child)
    elif operation == "split":
        result.pop(index)
        for sign in (-1, 1):
            result.append(dict(parent, id=parent["id"]+f"-child{sign:+d}",
                               x=parent["x"]+sign*.5*parent["scale"],
                               scale=parent["scale"]/1.6, m=0., v=0.))
    elif operation == "prune":
        result.pop(index)
    elif operation == "reset":
        # Displayed m/v describe the opacity group in this mode, not the center.
        for row in result:
            if row["opacity"] > .01:
                row["opacity"] = .01
                row["m"] = row["v"] = 0.
    else:
        raise ValueError("unknown topology operation")
    return result


def density_profile(splats, x):
    x = np.asarray(x, float)
    transmission = np.ones_like(x)
    for s in splats:
        transmission *= 1 - s["opacity"]*np.exp(-.5*((x-s["x"])/s["scale"])**2)
    return 1-transmission


def density_target(x):
    return density_profile([dict(x=-.65, scale=.35, opacity=.8),
                            dict(x=.65, scale=.35, opacity=.8),
                            dict(x=-2.15, scale=.25, opacity=.5)], x)


def screen_gradient_stats(splats, shifts=(-.25, 0., .25)):
    """Actual mean magnitude of d(MSE)/d(screen center), in loss per pixel.

    Three shifted sample grids isolate the accumulation rule. They are not
    three perspective photographs and do not recover 3D geometry.
    """
    gradients=[]
    for shift in shifts:
        grid=np.linspace(-3, 3, 31)+shift
        prediction=density_profile(splats, grid)
        target=density_target(grid)
        alpha=np.array([s["opacity"]*np.exp(-.5*((grid-s["x"])/s["scale"])**2) for s in splats])
        g=[]
        for i,s in enumerate(splats):
            others=np.prod(np.delete(1-alpha, i, axis=0), axis=0)
            derivative=others*alpha[i]*(grid-s["x"])/s["scale"]**2
            g.append(float(np.mean(2*(prediction-target)*derivative)))
        gradients.append(g)
    return dict(per_view=np.array(gradients), mean_magnitude=np.mean(abs(np.array(gradients)), axis=0))


def raster_scene(count=24):
    """Deterministic screen-space splats; the first group overlaps strongly."""
    result=[]
    for i in range(count):
        overlap=i<12
        result.append(dict(id=f"s{i}", x=15+.18*math.sin(i) if overlap else 3+(i*7)%27,
                           y=11+.18*math.cos(i) if overlap else 2+(i*5)%20,
                           sx=3.2 if overlap else .7+(i%3)*.35,
                           sy=2.6 if overlap else .6+(i%4)*.25,
                           opacity=.65 if overlap else .35,
                           color=[.2+.6*((i*3)%7)/6, .15+.65*((i*5)%9)/8, .2+.5*(i%5)/4],
                           depth=2+i*.1))
    return result


def raster_image(splats, width=32, height=24, tile_size=8, cutoff=0., stop=0., target=None):
    """Tiled anisotropic 2D raster with analytic d(MSE)/d(first center x).

    cutoff bounds Gaussian weight, not final alpha. Zero keeps all tails.
    Early termination occurs before the next splat once T < stop. The discarded
    tail is replaced by background. This bound does not guarantee gradients.
    """
    if not 0 <= cutoff < 1 or not 0 <= stop <= 1 or int(tile_size)!=tile_size or tile_size<1:
        raise ValueError("invalid raster approximation settings")
    background=np.ones(3); image=np.empty((height,width,3)); gradient=0.
    ordered=sorted(enumerate(splats), key=lambda pair:(pair[1]["depth"],pair[0]))
    qmax=-2*math.log(cutoff) if cutoff else math.inf
    candidates=0; evaluations=0; skipped=0; terminated=0; maximum_tile=0
    for ty in range(0,height,tile_size):
        for tx in range(0,width,tile_size):
            x1=min(tx+tile_size,width)-1; y1=min(ty+tile_size,height)-1
            tile=[]
            for original,s in ordered:
                rx,ry=math.sqrt(qmax)*s["sx"],math.sqrt(qmax)*s["sy"]
                if s["x"]+rx>=tx and s["x"]-rx<=x1 and s["y"]+ry>=ty and s["y"]-ry<=y1:
                    tile.append((original,s))
            candidates+=len(tile); maximum_tile=max(maximum_tile,len(tile))
            for y in range(ty,y1+1):
                for x in range(tx,x1+1):
                    T=1.; value=np.zeros(3); ledger=[]
                    for original,s in tile:
                        if T < stop:
                            terminated+=1; break
                        evaluations+=1
                        dx,dy=x-s["x"],y-s["y"]
                        q=(dx/s["sx"])**2+(dy/s["sy"])**2
                        if q>qmax:
                            skipped+=1;continue
                        a=s["opacity"]*math.exp(-q/2)
                        c=np.asarray(s["color"])
                        ledger.append((original,s,a,T,dx,c))
                        value+=T*a*c;T*=1-a
                    value+=T*background;image[y,x]=value
                    if target is not None:
                        behind=background.copy()
                        for original,s,a,before,dx,c in reversed(ledger):
                            if original==0:
                                derivative=before*(c-behind)*a*dx/s["sx"]**2
                                gradient+=float(2*(value-np.asarray(target)[y,x])@derivative)/(width*height*3)
                            behind=a*c+(1-a)*behind
    return dict(image=image, center_gradient=gradient, evaluations=evaluations,
                skipped=skipped, terminated_pixels=terminated, tile_references=candidates,
                max_tile_splats=maximum_tile, image_bytes=image.nbytes)


def backward_layers(colors, alpha, background):
    """Per-channel derivative of composited RGB with respect to each alpha."""
    colors=np.asarray(colors,float); alpha=np.asarray(alpha,float); background=np.asarray(background,float)
    T=np.r_[1.,np.cumprod(1-alpha)[:-1]]
    behind=background.copy(); derivatives=np.empty_like(colors)
    for i in range(len(alpha)-1,-1,-1):
        derivatives[i]=T[i]*(colors[i]-behind)
        behind=alpha[i]*colors[i]+(1-alpha[i])*behind
    return dict(color=behind, alpha_derivatives=derivatives, transmittance=T)

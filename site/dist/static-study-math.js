import {validateScene,renderImage} from './render-scene.js';
export function studyScene(base,view,{opacity=1,scale=1,shift=0}={}){
  if(![opacity,scale,shift].every(Number.isFinite)||opacity<0||scale<=0)throw Error('Invalid scene adjustment');
  const scene=structuredClone(base);scene.camera=structuredClone(view.camera);scene.image_size_px=[...view.image_size_px];
  scene.camera.center=scene.camera.center.map((v,j)=>v+shift*scene.camera.world_to_camera[0][j]);
  for(const splat of scene.splats){splat.opacity=Math.min(1,splat.opacity*opacity);splat.scales=splat.scales.map(v=>v*scale);}
  return validateScene(scene);
}
export function compareImage(linear,target){
  const flat=target.flat(2);if(linear.length!==flat.length||!linear.length)throw Error('Image dimensions differ');
  let squared=0,absolute=0;for(let i=0;i<flat.length;i++){const d=linear[i]-flat[i];squared+=d*d;absolute+=Math.abs(d);}
  const mse=squared/flat.length;return {mse,l1:absolute/flat.length,psnr:mse===0?Infinity:-10*Math.log10(mse)};
}
export function renderStudy(base,view,adjustment){const scene=studyScene(base,view,adjustment),image=renderImage(scene);return {scene,image,metrics:compareImage(image.linear,view.target_linear)};}

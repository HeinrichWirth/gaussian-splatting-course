import {mountTrack,mountLedger,mountRegion} from './labs/photo-inspection.js';
import {mountBell as mountRenderBell,mountPlane as mountRenderPlane,mountLayers as mountRenderLayers} from './labs/render-foundations.js';
import {mountVolume as mountRenderVolume,mountProjection as mountRenderProjection} from './labs/render-geometry.js';
import {mountRenderer} from './labs/render-scene.js';
import {mountFlatTraining,mountParameterization,mountAdam} from './labs/static-learning.js';
import {mountLossSH,mountDensity as mountTrainingDensity,mountRaster} from './labs/static-training.js';
import {mountTrainingStudy} from './labs/static-study.js';
import {mountDirectional,mountFiltering} from './labs/render-appearance.js';
import {mountFrames as mountCoordinateFrames,mountBasis,mountPose as mountCameraPose,mountProjection,mountRays,mountDistortion} from './labs/camera-geometry.js';
import {mountResiduals,mountGradient,mountChain,mountSystem} from './labs/estimation.js';
import {mountIntrinsics,mountPose as mountEstimatedPose,mountMultiview as mountCalibration,mountPhotographs} from './labs/calibration.js';
import {mountMatches,mountEpipolar,mountPose as mountSfmPose,mountTracks,mountBundle,mountPipeline} from './labs/sfm.js';
import {mountSensor,mountField,mountFocus,mountShutter,mountNoise,mountColor,mountCapture as mountCameraCapture} from './labs/camera.js';
import {mountNumbers,mountCode,mountImage,photoGallery} from './labs/preparation.js';
import {mountScene,mountBell} from './labs/foundations.js';
import {mountPlane,mountCovariance} from './labs/plane.js';
import {mountEditor} from './labs/editor.js';
import {mountLoss,mountDescent,mountAutograd,mountFitting} from './labs/learning.js';
import {mountFrames, mountPerspective, mountEllipsoid, mountFootprint} from './labs/geometry3d.js';
import {mountVisibility, mountHarmonics, mountMultiview, mountDensity} from './labs/render-training.js';
import {mountTiles, mountCapture, mountBuildScene, mountEvaluation} from './labs/reconstruction.js';
import {mountMotionViews, mountTrajectory, mountPersistent} from './labs/motion.js';
import {mountDeformField, mountDynamicFit} from './labs/deformation.js';
import {mountStorageBudget, mountStaticCodec, mountMotionCodec, mountCodecStudy} from './labs/compression.js';

// The disclosure beside each experiment opens the same module that draws it.
export const experiments = {
  'learning-flat':[mountFlatTraining,'static-learning'], 'learning-parameters':[mountParameterization,'static-learning'],
  'learning-adam':[mountAdam,'static-learning'], 'learning-loss-sh':[mountLossSH,'static-training'],
  'learning-density':[mountTrainingDensity,'static-training'], 'learning-raster':[mountRaster,'static-training'],
  'learning-study':[mountTrainingStudy,'static-study'],
  'render-bell':[mountRenderBell,'render-foundations'], 'render-plane':[mountRenderPlane,'render-foundations'],
  'render-layers':[mountRenderLayers,'render-foundations'], 'render-volume':[mountRenderVolume,'render-geometry'],
  'render-projection':[mountRenderProjection,'render-geometry'], 'render-scene':[mountRenderer,'render-scene'],
  'render-directional':[mountDirectional,'render-appearance'], 'render-filtering':[mountFiltering,'render-appearance'],
  'sfm-matches':[mountMatches,'sfm'], 'sfm-epipolar':[mountEpipolar,'sfm'],
  'sfm-pose':[mountSfmPose,'sfm'], 'sfm-tracks':[mountTracks,'sfm'], 'sfm-bundle':[mountBundle,'sfm'],
  'sfm-pipeline':[mountPipeline,'sfm'],
  'geometry-frames':[mountCoordinateFrames,'camera-geometry'], 'geometry-basis':[mountBasis,'camera-geometry'],
  'geometry-pose':[mountCameraPose,'camera-geometry'], 'geometry-project':[mountProjection,'camera-geometry'],
  'geometry-rays':[mountRays,'camera-geometry'], 'geometry-distortion':[mountDistortion,'camera-geometry'],
  'estimation-residuals':[mountResiduals,'estimation'], 'estimation-gradient':[mountGradient,'estimation'],
  'estimation-chain':[mountChain,'estimation'], 'estimation-system':[mountSystem,'estimation'],
  'calibration-intrinsics':[mountIntrinsics,'calibration'], 'calibration-pose':[mountEstimatedPose,'calibration'],
  'calibration-multiview':[mountCalibration,'calibration'], 'calibration-photographs':[mountPhotographs,'calibration'],
  'prep-numbers':[mountNumbers,'preparation'], 'prep-code':[mountCode,'preparation'], 'prep-image':[mountImage,'preparation'],
  'camera-sensor':[mountSensor,'camera'], 'camera-field':[mountField,'camera'], 'camera-focus':[mountFocus,'camera'],
  'camera-shutter':[mountShutter,'camera'], 'camera-noise':[mountNoise,'camera'], 'camera-color':[mountColor,'camera'], 'camera-capture':[mountCameraCapture,'camera'],
  'camera-photos-field':[photoGallery('focal-length'),'preparation'], 'camera-photos-focus':[photoGallery('aperture'),'preparation'],
  'camera-photos-shutter':[photoGallery('shutter'),'preparation'], 'camera-photos-noise':[photoGallery('noise'),'preparation'], 'camera-photos-color':[photoGallery('white-balance'),'preparation'],
  'photo-track': [mountTrack,'photo-inspection'], 'photo-ledger': [mountLedger,'photo-inspection'],
  'photo-region': [mountRegion,'photo-inspection'],
  scene: [mountScene, 'foundations'], bell: [mountBell, 'foundations'],
  plane: [mountPlane, 'plane'], covariance: [mountCovariance, 'plane'], editor: [mountEditor, 'editor'],
  loss: [mountLoss, 'learning'], descent: [mountDescent, 'learning'],
  autograd: [mountAutograd, 'learning'], fitting: [mountFitting, 'learning'],
  frames: [mountFrames, 'geometry3d'], perspective: [mountPerspective, 'geometry3d'],
  ellipsoid: [mountEllipsoid, 'geometry3d'], footprint: [mountFootprint, 'geometry3d'],
  visibility: [mountVisibility, 'render-training'], harmonics: [mountHarmonics, 'render-training'],
  multiview: [mountMultiview, 'render-training'], density: [mountDensity, 'render-training'],
  tiles: [mountTiles, 'reconstruction'], capture: [mountCapture, 'reconstruction'],
  buildscene: [mountBuildScene, 'reconstruction'], evaluation: [mountEvaluation, 'reconstruction'],
  'motion-views': [mountMotionViews, 'motion'], trajectory: [mountTrajectory, 'motion'],
  persistent: [mountPersistent, 'motion'], 'deform-field': [mountDeformField, 'deformation'],
  'dynamic-fit': [mountDynamicFit, 'deformation'], storageBudget: [mountStorageBudget, 'compression'],
  staticCodec: [mountStaticCodec, 'compression'], motionCodec: [mountMotionCodec, 'compression'],
  codecStudy: [mountCodecStudy, 'compression'],
};

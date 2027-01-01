// Shows model.splat. The page passes a matrix that puts the object upright with its middle at the origin.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { SparkRenderer, SplatMesh } from "./spark.module.min.js";

const box = document.getElementById("splat");
const view = JSON.parse(box.dataset.view);
try {
  const renderer = new THREE.WebGLRenderer({ antialias: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  box.prepend(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xe7e5e0);
  scene.add(new SparkRenderer({ renderer }));
  const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 100);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.minDistance = 0.4;
  controls.maxDistance = 8;
  controls.enablePan = false;
  const start = () => { camera.position.set(...view.camera); controls.target.set(0, 0, 0); controls.update(); };
  const fit = () => {
    if (!box.clientWidth) return;  // hidden behind the other tab
    renderer.setSize(box.clientWidth, box.clientHeight);
    camera.aspect = box.clientWidth / box.clientHeight;
    // On a narrow phone, widen the view so that the whole object still fits.
    camera.fov = camera.aspect < 1 ? 2 * Math.atan(Math.tan(Math.PI / 9) / camera.aspect) * 180 / Math.PI : 40;
    camera.updateProjectionMatrix();
  };
  const splats = new SplatMesh({ url: "model.splat" });
  const matrix = new THREE.Matrix4().set(...view.matrix.flat());
  matrix.decompose(splats.position, splats.quaternion, splats.scale);
  scene.add(splats);
  new ResizeObserver(fit).observe(box);
  fit(); start();
  document.getElementById("splat-reset").addEventListener("click", start);
  renderer.setAnimationLoop(() => { if (box.clientWidth) { controls.update(); renderer.render(scene, camera); } });
  await splats.initialized;
  box.dataset.ready = "yes";
  document.getElementById("splat-status").hidden = true;
} catch (error) {
  console.error(error);
  document.getElementById("splat-status").textContent = "The realistic view could not be shown on this device.";
}

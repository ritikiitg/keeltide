import React, { useRef, useEffect } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

const hue = (id) => (id * 47) % 360;
const LAYER_UNIT = 2; // world height per block layer

export default function Scene3D({ data, time }) {
  const mountRef = useRef(null);
  const st = useRef(null);

  // ---- one-time scene setup ----
  useEffect(() => {
    const mount = mountRef.current;
    const w = mount.clientWidth || 600;
    const h = mount.clientHeight || 400;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0e1117);
    const camera = new THREE.PerspectiveCamera(50, w / h, 0.1, 8000);
    camera.position.set(0, 160, 220);
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.setSize(w, h);
    mount.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;

    scene.add(new THREE.AmbientLight(0xffffff, 0.65));
    const dir = new THREE.DirectionalLight(0xffffff, 0.85);
    dir.position.set(120, 240, 120);
    scene.add(dir);

    const floorGroup = new THREE.Group();
    const blockGroup = new THREE.Group();
    scene.add(floorGroup, blockGroup);

    let raf;
    const loop = () => {
      controls.update();
      renderer.render(scene, camera);
      raf = requestAnimationFrame(loop);
    };
    loop();

    const onResize = () => {
      const W = mount.clientWidth, H = mount.clientHeight;
      if (!W || !H) return;
      camera.aspect = W / H;
      camera.updateProjectionMatrix();
      renderer.setSize(W, H);
    };
    window.addEventListener("resize", onResize);

    st.current = { scene, camera, renderer, controls, floorGroup, blockGroup, mount, origins: null };
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", onResize);
      renderer.dispose();
      if (renderer.domElement.parentNode === mount) mount.removeChild(renderer.domElement);
    };
  }, []);

  // ---- rebuild bay floors when the instance changes ----
  useEffect(() => {
    const s = st.current;
    if (!s || !data) return;
    const { floorGroup, controls, camera } = s;
    while (floorGroup.children.length) floorGroup.remove(floorGroup.children[0]);

    const gap = 10;
    const total = data.bays.reduce((acc, b) => acc + b.width + gap, -gap);
    let cx = -total / 2;
    const origins = [];
    let maxDepth = 0;
    data.bays.forEach((b) => {
      origins.push(cx);
      maxDepth = Math.max(maxDepth, b.height);
      const geo = new THREE.BoxGeometry(b.width, 1, b.height);
      const floor = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: 0x1c2230 }));
      floor.position.set(cx + b.width / 2, -0.5, b.height / 2);
      floorGroup.add(floor);
      const edges = new THREE.LineSegments(
        new THREE.EdgesGeometry(geo),
        new THREE.LineBasicMaterial({ color: 0x3a4250 })
      );
      edges.position.copy(floor.position);
      floorGroup.add(edges);
      cx += b.width + gap;
    });
    s.origins = origins;
    controls.target.set(0, 6, maxDepth / 2);
    camera.position.set(0, Math.max(120, total * 0.5), Math.max(150, total * 0.7));
    controls.update();
  }, [data]);

  // ---- rebuild present blocks whenever time (or instance) changes ----
  useEffect(() => {
    const s = st.current;
    if (!s || !data || !s.origins) return;
    const { blockGroup, origins } = s;
    while (blockGroup.children.length) blockGroup.remove(blockGroup.children[0]);

    for (const p of data.placements) {
      if (!(p.entry <= time && time < p.exit)) continue;
      let minx = 1e9, miny = 1e9, maxx = -1e9, maxy = -1e9;
      for (const L of p.layers)
        for (const v of L) {
          if (v[0] < minx) minx = v[0];
          if (v[0] > maxx) maxx = v[0];
          if (v[1] < miny) miny = v[1];
          if (v[1] > maxy) maxy = v[1];
        }
      const w = Math.max(0.5, maxx - minx);
      const d = Math.max(0.5, maxy - miny);
      const hgt = Math.max(1, p.layers.length) * LAYER_UNIT;
      const tardy = p.exit > p.due;
      const geo = new THREE.BoxGeometry(w, hgt, d);
      const mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(`hsl(${hue(p.block_id)},62%,55%)`),
        emissive: tardy ? new THREE.Color(0x4a1010) : new THREE.Color(0x000000),
        roughness: 0.7,
      });
      const mesh = new THREE.Mesh(geo, mat);
      const ox = origins[p.bay] ?? 0;
      mesh.position.set(ox + p.x + (minx + maxx) / 2, hgt / 2, p.y + (miny + maxy) / 2);
      blockGroup.add(mesh);
      if (tardy) {
        const e = new THREE.LineSegments(
          new THREE.EdgesGeometry(geo),
          new THREE.LineBasicMaterial({ color: 0xf85149 })
        );
        e.position.copy(mesh.position);
        blockGroup.add(e);
      }
    }
  }, [data, time]);

  return <div ref={mountRef} style={{ width: "100%", height: "100%" }} />;
}

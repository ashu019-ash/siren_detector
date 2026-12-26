import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { Reflector } from 'three/examples/jsm/objects/Reflector.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import type { DirectionMode, MotionMode } from '../data/projectMetrics';

interface AcousticRadarSceneProps {
  direction: DirectionMode;
  motion: MotionMode;
  isWarning: boolean;
}

/** Generate a procedural radial soft-glow sprite for realistic mist/rain particles. */
function createParticleTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 64;
  canvas.height = 64;
  const ctx = canvas.getContext('2d')!;
  const grad = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
  grad.addColorStop(0, 'rgba(255, 255, 255, 1)');
  grad.addColorStop(0.35, 'rgba(200, 240, 255, 0.55)');
  grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

/** Generate a procedural wet-asphalt roughness/bump texture for PBR road realism. */
function createAsphaltTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 512;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = '#30343b';
  ctx.fillRect(0, 0, 512, 512);

  // Micro-aggregate grain + damp puddle patches
  for (let i = 0; i < 16000; i++) {
    const x = Math.random() * 512;
    const y = Math.random() * 512;
    const v = 35 + Math.floor(Math.random() * 45);
    ctx.fillStyle = `rgb(${v},${v},${v})`;
    ctx.fillRect(x, y, 2, 2);
  }
  for (let i = 0; i < 18; i++) {
    const x = Math.random() * 512;
    const y = Math.random() * 512;
    const r = 24 + Math.random() * 55;
    const g = ctx.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0, 'rgba(18, 22, 28, 0.55)');
    g.addColorStop(1, 'rgba(48, 52, 59, 0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(6, 6);
  return tex;
}

/** Build a procedural night-urban HDRI environment scene for PMREM IBL reflections. */
function buildProceduralHdriEnv(renderer: THREE.WebGLRenderer): THREE.Texture {
  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();

  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x04070e);

  // Cool moonlight sky dome
  const skyGeo = new THREE.SphereGeometry(30, 32, 16);
  const skyMat = new THREE.MeshBasicMaterial({
    color: 0x0b1628,
    side: THREE.BackSide,
  });
  envScene.add(new THREE.Mesh(skyGeo, skyMat));

  // High-intensity HDR light strips for realistic automotive clearcoat reflections
  const stripConfigs = [
    { pos: [0, 12, -12], scale: [18, 0.8, 0.5], color: 0x93c5fd, intensity: 4.5 },
    { pos: [-14, 6, 0], scale: [0.5, 1.2, 22], color: 0x00e5ff, intensity: 5.0 },
    { pos: [14, 6, 0], scale: [0.5, 1.2, 22], color: 0xff3b4e, intensity: 4.0 },
    { pos: [0, 14, 10], scale: [14, 0.6, 0.6], color: 0xe2e8f0, intensity: 3.2 },
  ];
  stripConfigs.forEach((cfg) => {
    const geo = new THREE.BoxGeometry(cfg.scale[0], cfg.scale[1], cfg.scale[2]);
    const mat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(cfg.color).multiplyScalar(cfg.intensity),
    });
    const m = new THREE.Mesh(geo, mat);
    m.position.set(cfg.pos[0], cfg.pos[1], cfg.pos[2]);
    envScene.add(m);
  });

  const envRT = pmrem.fromScene(envScene, 0.04);
  pmrem.dispose();
  return envRT.texture;
}

export const AcousticRadarScene: React.FC<AcousticRadarSceneProps> = ({
  direction,
  motion,
  isWarning,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const stateRef = useRef({ direction, motion, isWarning });

  useEffect(() => {
    stateRef.current = { direction, motion, isWarning };
  }, [direction, motion, isWarning]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const width = container.clientWidth;
    const height = Math.max(container.clientHeight, 1);

    // 1. Scene & Volumetric Fog
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x050811);
    scene.fog = new THREE.FogExp2(0x050811, 0.036);

    const camera = new THREE.PerspectiveCamera(44, width / height, 0.1, 140);
    camera.position.set(0, 5.2, 14.5);
    camera.lookAt(0, 0.7, -1.5);

    // 2. Renderer with ACES Filmic Color Grading & Soft Shadows
    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.12;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(renderer.domElement);

    // 3. HDRI Image-Based Lighting (PMREM)
    const envMap = buildProceduralHdriEnv(renderer);
    scene.environment = envMap;

    // 4. Key, Rim & Soft Shadow Lights
    const hemiLight = new THREE.HemisphereLight(0x38bdf8, 0x090d16, 0.45);
    scene.add(hemiLight);

    const moonKeyLight = new THREE.DirectionalLight(0xcbd5e1, 1.8);
    moonKeyLight.position.set(9, 14, 10);
    moonKeyLight.castShadow = true;
    moonKeyLight.shadow.mapSize.set(2048, 2048);
    moonKeyLight.shadow.camera.near = 1;
    moonKeyLight.shadow.camera.far = 45;
    moonKeyLight.shadow.camera.left = -14;
    moonKeyLight.shadow.camera.right = 14;
    moonKeyLight.shadow.camera.top = 14;
    moonKeyLight.shadow.camera.bottom = -14;
    moonKeyLight.shadow.bias = -0.0005;
    moonKeyLight.shadow.radius = 4; // Soft shadow penumbra
    scene.add(moonKeyLight);

    // 5. Planar Reflection (Wet Asphalt Mirror + Translucent PBR Asphalt Overlay)
    const reflectorGeo = new THREE.PlaneGeometry(44, 44);
    const reflector = new Reflector(reflectorGeo, {
      clipBias: 0.003,
      textureWidth: Math.min(width * window.devicePixelRatio, 1024),
      textureHeight: Math.min(height * window.devicePixelRatio, 1024),
      color: 0x3a4352,
    });
    reflector.rotation.x = -Math.PI / 2;
    reflector.position.y = -0.01;
    scene.add(reflector);

    const asphaltTex = createAsphaltTexture();
    const roadOverlayGeo = new THREE.PlaneGeometry(44, 44);
    const roadOverlayMat = new THREE.MeshStandardMaterial({
      color: 0x0b0f17,
      roughness: 0.32,
      metalness: 0.25,
      roughnessMap: asphaltTex,
      bumpMap: asphaltTex,
      bumpScale: 0.03,
      transparent: true,
      opacity: 0.72,
      envMapIntensity: 1.1,
    });
    const roadOverlay = new THREE.Mesh(roadOverlayGeo, roadOverlayMat);
    roadOverlay.rotation.x = -Math.PI / 2;
    roadOverlay.position.y = 0.0;
    roadOverlay.receiveShadow = true;
    scene.add(roadOverlay);

    // Dashed lane markings (PBR matte paint)
    const laneMat = new THREE.MeshStandardMaterial({
      color: 0x64748b,
      roughness: 0.75,
      metalness: 0.05,
    });
    [-2.8, 2.8].forEach((laneX) => {
      for (let z = -18; z <= 14; z += 3.2) {
        const dash = new THREE.Mesh(new THREE.PlaneGeometry(0.14, 1.5), laneMat);
        dash.rotation.x = -Math.PI / 2;
        dash.position.set(laneX, 0.008, z);
        dash.receiveShadow = true;
        scene.add(dash);
      }
    });

    // Subtle concentric acoustic radar rings on the wet road
    [2.6, 5.2, 8.2, 11.5].forEach((radius, idx) => {
      const geo = new THREE.RingGeometry(radius - 0.025, radius + 0.025, 96);
      const mat = new THREE.MeshBasicMaterial({
        color: idx === 0 ? 0x00e5ff : 0x1e293b,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: idx === 0 ? 0.55 : 0.32,
      });
      const ring = new THREE.Mesh(geo, mat);
      ring.rotation.x = -Math.PI / 2;
      ring.position.set(0, 0.012, 3.8);
      scene.add(ring);
    });

    // 6. Ego Stereo Receiver Vehicle (PBR Clearcoat + Tinted Glass)
    const receiverGroup = new THREE.Group();
    receiverGroup.position.set(0, 0, 3.8);

    const egoPaintMat = new THREE.MeshPhysicalMaterial({
      color: 0x0f172a,
      metalness: 0.85,
      roughness: 0.22,
      clearcoat: 1.0,
      clearcoatRoughness: 0.08,
      envMapIntensity: 1.6,
    });
    const glassMat = new THREE.MeshPhysicalMaterial({
      color: 0x020617,
      metalness: 0.1,
      roughness: 0.05,
      transmission: 0.45,
      ior: 1.5,
      clearcoat: 1.0,
      envMapIntensity: 1.8,
    });
    const tireMat = new THREE.MeshStandardMaterial({
      color: 0x090b0f,
      roughness: 0.88,
      metalness: 0.05,
    });

    const egoChassis = new THREE.Mesh(new THREE.BoxGeometry(1.78, 0.52, 3.3), egoPaintMat);
    egoChassis.position.y = 0.42;
    egoChassis.castShadow = true;
    egoChassis.receiveShadow = true;
    receiverGroup.add(egoChassis);

    const egoCabin = new THREE.Mesh(new THREE.BoxGeometry(1.42, 0.46, 1.75), glassMat);
    egoCabin.position.set(0, 0.88, 0.15);
    egoCabin.castShadow = true;
    receiverGroup.add(egoCabin);

    // Ego wheels
    const wheelGeo = new THREE.CylinderGeometry(0.28, 0.28, 0.22, 20);
    wheelGeo.rotateZ(Math.PI / 2);
    [
      [-0.88, 0.28, 1.05],
      [0.88, 0.28, 1.05],
      [-0.88, 0.28, -1.05],
      [0.88, 0.28, -1.05],
    ].forEach(([wx, wy, wz]) => {
      const wheel = new THREE.Mesh(wheelGeo, tireMat);
      wheel.position.set(wx, wy, wz);
      wheel.castShadow = true;
      receiverGroup.add(wheel);
    });

    // Stereo Mic Array Nodes (Left & Right)
    const micGeo = new THREE.SphereGeometry(0.11, 20, 20);
    const leftMicMat = new THREE.MeshStandardMaterial({
      color: 0x00e5ff,
      emissive: 0x00e5ff,
      emissiveIntensity: 2.2,
    });
    const rightMicMat = new THREE.MeshStandardMaterial({
      color: 0x00e5ff,
      emissive: 0x00e5ff,
      emissiveIntensity: 2.2,
    });
    const leftMic = new THREE.Mesh(micGeo, leftMicMat);
    const rightMic = new THREE.Mesh(micGeo, rightMicMat);
    leftMic.position.set(-0.92, 0.72, -0.2);
    rightMic.position.set(0.92, 0.72, -0.2);
    receiverGroup.add(leftMic, rightMic);

    scene.add(receiverGroup);

    // 7. Emergency Vehicle (PBR Clearcoat Body, Tinted Glass, Emissive Lightbar, Volumetric Headlights)
    const emergencyGroup = new THREE.Group();

    const ambPaintMat = new THREE.MeshPhysicalMaterial({
      color: 0xf1f5f9,
      metalness: 0.35,
      roughness: 0.18,
      clearcoat: 1.0,
      clearcoatRoughness: 0.06,
      envMapIntensity: 1.5,
    });
    const ambBody = new THREE.Mesh(new THREE.BoxGeometry(1.9, 1.05, 3.85), ambPaintMat);
    ambBody.position.y = 0.72;
    ambBody.castShadow = true;
    ambBody.receiveShadow = true;
    emergencyGroup.add(ambBody);

    const ambCab = new THREE.Mesh(new THREE.BoxGeometry(1.68, 0.65, 1.15), glassMat);
    ambCab.position.set(0, 1.38, 0.75);
    ambCab.castShadow = true;
    emergencyGroup.add(ambCab);

    const stripeMat = new THREE.MeshStandardMaterial({
      color: 0xff3b4e,
      emissive: 0xff3b4e,
      emissiveIntensity: 0.9,
      roughness: 0.25,
    });
    const stripe = new THREE.Mesh(new THREE.BoxGeometry(1.93, 0.16, 3.87), stripeMat);
    stripe.position.y = 0.66;
    emergencyGroup.add(stripe);

    [
      [-0.92, 0.3, 1.2],
      [0.92, 0.3, 1.2],
      [-0.92, 0.3, -1.2],
      [0.92, 0.3, -1.2],
    ].forEach(([wx, wy, wz]) => {
      const w = new THREE.Mesh(wheelGeo, tireMat);
      w.position.set(wx, wy, wz);
      w.castShadow = true;
      emergencyGroup.add(w);
    });

    // High-intensity Bloom-ready Emergency Lightbar
    const beaconGeo = new THREE.BoxGeometry(0.56, 0.16, 0.32);
    const redBeaconMat = new THREE.MeshStandardMaterial({
      color: 0xff3b4e,
      emissive: 0xff3b4e,
      emissiveIntensity: 4.0,
    });
    const cyanBeaconMat = new THREE.MeshStandardMaterial({
      color: 0x00e5ff,
      emissive: 0x00e5ff,
      emissiveIntensity: 4.0,
    });
    const redBeacon = new THREE.Mesh(beaconGeo, redBeaconMat);
    const cyanBeacon = new THREE.Mesh(beaconGeo, cyanBeaconMat);
    redBeacon.position.set(-0.36, 1.76, 0.75);
    cyanBeacon.position.set(0.36, 1.76, 0.75);
    emergencyGroup.add(redBeacon, cyanBeacon);

    const beaconLightRed = new THREE.PointLight(0xff3b4e, 8.0, 16, 1.6);
    beaconLightRed.position.set(-0.4, 2.0, 0.75);
    const beaconLightCyan = new THREE.PointLight(0x00e5ff, 8.0, 16, 1.6);
    beaconLightCyan.position.set(0.4, 2.0, 0.75);
    emergencyGroup.add(beaconLightRed, beaconLightCyan);

    // Volumetric Headlight Cones (Additive Mist Beams)
    const coneGeo = new THREE.ConeGeometry(1.35, 6.5, 24, 1, true);
    coneGeo.rotateX(Math.PI / 2);
    const coneMat = new THREE.MeshBasicMaterial({
      color: 0xe0f2fe,
      transparent: true,
      opacity: 0.09,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const leftBeam = new THREE.Mesh(coneGeo, coneMat);
    leftBeam.position.set(-0.58, 0.55, 5.1);
    const rightBeam = new THREE.Mesh(coneGeo, coneMat);
    rightBeam.position.set(0.58, 0.55, 5.1);
    emergencyGroup.add(leftBeam, rightBeam);

    // Headlight emissive lenses
    const hlMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      emissive: 0xe0f2fe,
      emissiveIntensity: 3.5,
    });
    [-0.58, 0.58].forEach((hx) => {
      const hl = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.14, 0.08), hlMat);
      hl.position.set(hx, 0.52, 1.94);
      emergencyGroup.add(hl);
    });

    emergencyGroup.position.set(-4.2, 0, -6.5);
    scene.add(emergencyGroup);

    // 8. Expanding Doppler Wavefront Rings
    const wavefronts: { mesh: THREE.Mesh; phase: number }[] = [];
    const waveCount = 6;
    for (let i = 0; i < waveCount; i++) {
      const waveGeo = new THREE.RingGeometry(0.95, 1.03, 72);
      const waveMat = new THREE.MeshBasicMaterial({
        color: 0xff3b4e,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.55,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const waveMesh = new THREE.Mesh(waveGeo, waveMat);
      waveMesh.rotation.x = -Math.PI / 2;
      waveMesh.position.y = 0.04;
      scene.add(waveMesh);
      wavefronts.push({ mesh: waveMesh, phase: i / waveCount });
    }

    // 9. Particle System (Soft-sprite Atmospheric Rain/Mist + Acoustic Energy)
    const particleCount = 420;
    const particlePositions = new Float32Array(particleCount * 3);
    const particleSpeeds = new Float32Array(particleCount);
    for (let i = 0; i < particleCount; i++) {
      particlePositions[i * 3] = (Math.random() - 0.5) * 26;
      particlePositions[i * 3 + 1] = Math.random() * 6.5 + 0.15;
      particlePositions[i * 3 + 2] = (Math.random() - 0.5) * 26;
      particleSpeeds[i] = 0.4 + Math.random() * 1.1;
    }
    const particleGeo = new THREE.BufferGeometry();
    particleGeo.setAttribute('position', new THREE.BufferAttribute(particlePositions, 3));
    const particleMat = new THREE.PointsMaterial({
      map: createParticleTexture(),
      color: 0x7dd3fc,
      size: 0.18,
      transparent: true,
      opacity: 0.5,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const particles = new THREE.Points(particleGeo, particleMat);
    scene.add(particles);

    // 10. Post-Processing Color Grading & UnrealBloom
    const composer = new EffectComposer(renderer);
    composer.addPass(new RenderPass(scene, camera));
    const bloomPass = new UnrealBloomPass(
      new THREE.Vector2(width, height),
      0.55,
      0.45,
      0.85
    );
    composer.addPass(bloomPass);
    composer.addPass(new OutputPass());

    // Pointer-drag camera orbit
    let targetYaw = 0;
    let targetPitch = 0;
    let currentYaw = 0;
    let currentPitch = 0;

    const handlePointerMove = (e: PointerEvent) => {
      const rect = container.getBoundingClientRect();
      const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      const ny = ((e.clientY - rect.top) / rect.height) * 2 - 1;
      targetYaw = nx * 0.45;
      targetPitch = ny * 0.18;
    };
    container.addEventListener('pointermove', handlePointerMove);

    const resizeObserver = new ResizeObserver(() => {
      if (!container) return;
      const w = container.clientWidth;
      const h = Math.max(container.clientHeight, 1);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
      composer.setSize(w, h);
    });
    resizeObserver.observe(container);

    const clock = new THREE.Clock();
    let frameId = 0;

    const animate = () => {
      frameId = requestAnimationFrame(animate);
      const elapsed = clock.getElapsedTime();
      const { direction: dir, motion: mot, isWarning: warn } = stateRef.current;

      currentYaw += (targetYaw - currentYaw) * 0.05;
      currentPitch += (targetPitch - currentPitch) * 0.05;
      const camRadius = 15.5;
      camera.position.x = Math.sin(currentYaw) * camRadius;
      camera.position.z = Math.cos(currentYaw) * camRadius;
      camera.position.y = 5.0 + currentPitch * 4.5;
      camera.lookAt(0, 0.75, -1.2);

      // Emergency vehicle lane & motion
      const targetX = dir === 'left' ? -4.2 : dir === 'right' ? 4.2 : 0;
      emergencyGroup.position.x += (targetX - emergencyGroup.position.x) * 0.06;

      let targetZ = -5.5;
      if (mot === 'approaching') {
        const cycle = (elapsed * 0.32) % 1;
        targetZ = -12.0 + cycle * 10.0;
      } else if (mot === 'receding') {
        const cycle = (elapsed * 0.32) % 1;
        targetZ = -2.0 - cycle * 10.0;
      } else {
        targetZ = -6.0 + Math.sin(elapsed * 1.1) * 0.35;
      }
      emergencyGroup.position.z += (targetZ - emergencyGroup.position.z) * 0.08;
      emergencyGroup.rotation.y =
        mot === 'receding' ? Math.PI : Math.atan2(-emergencyGroup.position.x, 10) * 0.2;

      // Stereo sensor pulse
      const leftScale = (dir === 'left' ? 1.35 : dir === 'center' ? 1.0 : 0.6) + Math.sin(elapsed * 7) * 0.1;
      const rightScale = (dir === 'right' ? 1.35 : dir === 'center' ? 1.0 : 0.6) + Math.sin(elapsed * 7) * 0.1;
      leftMic.scale.setScalar(leftScale);
      rightMic.scale.setScalar(rightScale);

      // Realistic alternating emergency lightbar strobe
      const strobe = Math.sin(elapsed * 16) > 0;
      beaconLightRed.intensity = strobe ? 12.0 : 0.5;
      beaconLightCyan.intensity = strobe ? 0.5 : 12.0;
      redBeaconMat.emissiveIntensity = strobe ? 5.5 : 0.2;
      cyanBeaconMat.emissiveIntensity = strobe ? 0.2 : 5.5;

      // Doppler wavefronts
      const waveSpeed = mot === 'approaching' ? 0.75 : mot === 'receding' ? 0.38 : 0.52;
      wavefronts.forEach((wf) => {
        wf.phase = (wf.phase + 0.008 * waveSpeed * 2.1) % 1;
        const scale = 0.9 + wf.phase * 11.5;
        wf.mesh.scale.set(scale, scale, 1);
        wf.mesh.position.x = emergencyGroup.position.x;
        wf.mesh.position.z = emergencyGroup.position.z;
        const mat = wf.mesh.material as THREE.MeshBasicMaterial;
        mat.opacity = (1 - wf.phase) * (warn ? 0.65 : 0.35);
        mat.color.setHex(warn ? 0xff3b4e : mot === 'receding' ? 0x38bdf8 : 0xffb020);
      });

      // Drift atmospheric mist/rain particles downward
      const posAttr = particleGeo.getAttribute('position') as THREE.BufferAttribute;
      for (let i = 0; i < particleCount; i++) {
        let py = posAttr.getY(i) - 0.018 * particleSpeeds[i];
        if (py < 0.1) py = 6.5;
        posAttr.setY(i, py);
      }
      posAttr.needsUpdate = true;

      composer.render();
    };

    animate();

    return () => {
      cancelAnimationFrame(frameId);
      resizeObserver.disconnect();
      container.removeEventListener('pointermove', handlePointerMove);
      envMap.dispose();
      asphaltTex.dispose();
      composer.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  return (
    <div
      ref={containerRef}
      className="relative h-full w-full cursor-grab active:cursor-grabbing"
      aria-label="Photorealistic 3D acoustic radar with PBR materials, soft shadows, planar reflections, volumetric fog, and bloom"
    />
  );
};

# `continuum-grasp`

**The science of natural touch, grip & soft-tissue squish — in `< 1 ms/frame` pure math.**  
*把自然的抓握、贴合与软组织形变，做成 1 毫秒纯数学。*

![ContinuumGrasp — Real-Time FEM Soft-Tissue & Persistent Grasp Engine](./og-preview.png)

🌐 **Interactive 3D FEM Showcase:** [https://nwylzw.github.io/continuum-grasp/](https://nwylzw.github.io/continuum-grasp/)  
📄 **Academic Paper Draft:** [*ContinuumGrasp: Real-Time Persistent Grasp Maintenance on Parametric and Deformable Continuous Surfaces*](./PAPER_OUTLINE.md) ([`PAPER_OUTLINE.md`](./PAPER_OUTLINE.md))  
🧪 **Reproducible 9,600-Frame Benchmark:** `node bench/benchmark.mjs`

`continuum-grasp` distills an anatomical grasping, SE(3) ergonomic clavicle–arm IK, hysteresis transition FSM, curved-surface dome contact, bilateral hand-holding, and compliant-tube manipulation architecture into a lightweight, pure ES-module library (`< 1 ms/frame` in Node.js / browser at 60 Hz, zero external dependencies, zero bundled assets).

---

## Why `continuum-grasp`?

Procedural and keyframed character interaction routinely breaks during **continuous spatial transitions**—walking alongside a handrail, sliding a grip along a partner's arm toward an anatomical stop (shoulder/axilla or chin/clavicle), transitioning from upright to seated/supine/side-lying/prone postures, patting a curved surface, or holding hands while swaying. Typical failure modes include:

- **Contact flickering & wrist snapping** near left/right symmetry planes or reach boundaries.
- **The "thumbs-up" opposition defect**, where 1-DOF finger wrappers fail to pre-oppose and pronate the thumb CMC joint, leaving the thumb protruding straight up.
- **Barrier tunneling & Z-kinks**, where global per-frame sweeps jump across a solid cylinder or hyperextend distal phalanges when smoothed naively.
- **Posture-locked elbow inversion**, where world-`+Y` elbow poles twist limbs toward the floor when a character reclines, lies on their side, or leans prone.

`continuum-grasp` solves these jointly in a unified, sub-millisecond analytical framework.

---

## Architecture Overview

```mermaid
flowchart LR
  subgraph Targets["1. Universal ContactTarget & BoundaryWall"]
    CT1["Cylinder / EllipticalCylinder<br/>(Handrail, Limbs, Elastic Tube)"]
    CT2["Dome Surface<br/>(Head-Pat, Soft Cushion)"]
    CT3["BilateralHand<br/>(Midpoint H_mid + Interlock)"]
    BW["BoundaryWall Stop Planes<br/>(Posts, Axilla, Chin/Clavicle)"]
  end

  subgraph Ergonomics["2. SE(3) Ergonomic Arm & Hysteresis FSM"]
    CF["SE(3) Chest Frame<br/>+ Clavicle SC Rhythm"]
    OPT["36-Step Polar Sweep<br/>+ 6-Iter Golden Section"]
    FSM["Hysteresis Transition FSM<br/>(RELEASED / APPROACH / GRASPED /<br/>HANDOFF / REGRASP_FLIP)"]
    SEP["Dual-Hand & Multi-Actor<br/>Axial Separation Guard"]
  end

  subgraph Contact["3. Anatomical Hand & Soft-Contact Solvers"]
    AH["Anatomical Hand Solver<br/>(4-Finger Chord + 2-DOF CMC +<br/>1-DOF Thumb Hinge + Trust-Region)"]
    DC["Dome Contact Solver<br/>(Boltzmann Softmin Anchor +<br/>13-Pt Palm Patch SDF Guard)"]
    BH["Bilateral Hold Solver<br/>(Opposing Palms + Half-Pitch<br/>Finger Interlock)"]
  end

  CT1 & BW --> OPT
  CF --> OPT --> FSM --> SEP
  SEP --> AH
  CT2 & CF --> DC
  CT3 & CF --> BH
```

```text
ContactTarget + BoundaryWalls ──► SE(3) Chest-Frame Clavicle/Arm IK ──► Hysteresis FSM / Dual-Hand Guard
                                                                                  │
                 ┌────────────────────────────────────────────────────────────────┼────────────────────────────┐
                 ▼                                                                ▼                            ▼
     wrapCylinderAnatomical()                                         computeDomeContactPose()     solveBilateralHandHold()
  (Circle/Ellipse, 2-DOF CMC, 1-DOF                                  (Softmin patch, 13-pt palm   (Reach-weighted H_mid,
   Thumb Hinge, Local Trust-Region)                                   SDF guard, draped digits)    opposing normals, interlock)
```

---

## Module Layout

| File | Responsibility |
| :--- | :--- |
| `src/math.js` | Self-contained `Vec3`, `Quat`, `Mat4`, Rodrigues rotation, Ericson 5.1.9 3D segment closest-points, swing–twist decomposition, bounded-velocity exponential filters. |
| `src/contact-target.js` | `BoundaryWall`, `Cylinder`, `EllipticalCylinder`, `Dome`, `BilateralHand`, dynamic `[uMinSafe, uMaxSafe]` slide-range solver, $C^1$ soft-stop deceleration, and zero-asset `createCompliantTubeSim`. |
| `src/grasp-fsm.js` | `extractChestFrame`, sternoclavicular `computeClavicleKinematics`, 2-pass oblique handshake arm IK with 3D capsule avoidance, `optimizeHandGrasp`, `createDynamicGraspFSM`, and `createDualHandCoordinator`. |
| `src/anatomical-hand.js` | `createCanonicalHandRig`, `wrapCylinderAnatomical` (4-finger sequential circle-chord + 2-DOF CMC opposition + 1-DOF MCP/IP hinge + local trust-region quadratic barrier), and `analyzeCylinderGrip`. |
| `src/dome-contact.js` | `computeDomeContactPose` (Boltzmann softmin anchor + 13-point palm patch SDF guard), `applyDomeContactFingers`, and `analyzeDomeContact`. |
| `src/bilateral-hold.js` | `computeBilateralMidpoint` ($H_{\text{mid}}$), `solveBilateralHandHold` (`palm_hold` and `finger_interlock` with half-pitch lateral stagger & inter-finger clearance telemetry). |
| `src/index.js` | Clean ES module public API barrel. |
| `bench/benchmark.mjs` | Zero-dependency Node.js benchmark & ablation suite (9,600 frames across 5 scenarios + 3 ablations). |

---

## Quick Start & Benchmark

Requires Node.js >= 18 (zero `npm install` needed):

```bash
node bench/benchmark.mjs
```

### Measured Standalone Benchmark Results (Node v22.22.2, 60 Hz, 1,200 frames/scenario)

| Scenario | Frames | Time (ms/frame) | Max Clip (mm) | Max Joint Jump (°/frame) | Flickers | Key Invariant Telemetry |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Handrail Slide + Post Stops | 1,200 | 0.903 | 1.26 | 4.97 | 0 | `handoffs=1`, `postViol=0`, `enc=206°` |
| Elliptical Limb + Axilla Stop (SE(3)) | 1,200 | 0.223 | 3.12 | 4.01 | 0 | `uSafe=[0.28, 0.90]`, `wallViol=0` |
| Bilateral Hold + Finger Interlock | 1,200 | 0.053 | 0.00 | 1.33 | 0 | `symErr<=4.9 mm`, `minFingerClr=6.9 mm` |
| Dome Pat & Compliant Cup | 1,200 | 0.265 | 0.00 | 1.48 | 0 | `minPalmClr=1.4 mm` |
| Dual-Hand Elastic Tube | 1,200 | 0.957 | 3.03 | 4.20 | 0 | `minGap=68.5 mm`, `gapViol=0`, `squish=2.8 mm` |

### Built-In Ablation Summary (1,200 frames each)

| Ablation | Variant | ms/frame | Max Clip (mm) | Max Jump / Switches | Quality / Stability Metric |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **A1: Barrier + Filter** | Hard-Clip (No Temporal Filter) | 0.197 | 0.00 | `13.85°` max (`6.45°` RMS) | `267°` enclosure |
| **A1: Barrier + Filter** | **Ours (Quadratic Barrier + Bounded Filter)** | **0.167** | **1.33** | **`5.86°` max (`2.50°` RMS)** | **`2.6×` lower RMS velocity jitter** |
| **A2: Transition FSM** | Greedy Per-Frame Switch | 0.210 | — | `165` switches (`131` flickers) | `16.4 mm` peak wrist jump |
| **A2: Transition FSM** | **Ours (Hysteresis + Debounce FSM)** | **0.601** | — | **`0` switches (`0` flickers)** | **`2.6 mm` peak wrist jump (`6.3×` lower)** |
| **A3: Thumb Model** | Legacy Fixed-Cap Thumb | — | 0.00 | — | `209°` enc, `26.88 mm` floating tip gap |
| **A3: Thumb Model** | **Ours (2-DOF CMC + 1-DOF Hinge)** | — | **0.00** | — | **`267°` enc (`+58°`), `1.13 mm` flush pad** |

---

## Usage & Engine Adapter Examples

### 1. Pure ES Module (Handrail Sliding with End-Post Stops)

```js
import {
  Vec3, createBoundaryWall, createCylinderTarget, computeSafeSlideRange,
  applySoftStopSlide, createActorRig, createDynamicGraspFSM,
  createCanonicalHandRig, initWorldHandState, wrapCylinderAnatomical
} from 'continuum-grasp'

const rail = createCylinderTarget({
  root: new Vec3(-0.45, 0.96, 0.34),
  tip:  new Vec3( 0.45, 0.96, 0.34),
  radius: 0.022,
  fixed: true,
  stopPlanes: [
    createBoundaryWall({ point: new Vec3(-0.42, 0.96, 0.34), normal: new Vec3( 1, 0, 0), label: 'start_post' }),
    createBoundaryWall({ point: new Vec3( 0.42, 0.96, 0.34), normal: new Vec3(-1, 0, 0), label: 'end_post' })
  ]
})

const safeRange = computeSafeSlideRange(rail, 0.062, 0.014)
const rig = createActorRig({ chestPos: new Vec3(-0.20, 1.24, 0) })
const fsm = createDynamicGraspFSM()
const handRigs = { L: createCanonicalHandRig('L'), R: createCanonicalHandRig('R') }
const temporal = { L: {}, R: {} }

function update(dt, desiredU) {
  const u = applySoftStopSlide(desiredU, safeRange.uMinSafe, safeRange.uMaxSafe, 0.05)
  const sample = rail.sample(u)
  const res = fsm.step(dt, rig, sample)

  for (const side of ['L', 'R']) {
    const h = res.hands[side]
    if (h.blend <= 0.01) { temporal[side] = {}; continue }
    const handState = initWorldHandState(handRigs[side], h.wristGoal, h.normal, h.forward)
    wrapCylinderAnatomical(handState, {
      centre: sample.point, axis: sample.axis,
      normal: h.normal, forward: h.forward,
      radius: sample.radius, stopPlanes: rail.stopPlanes
    }, { weight: h.blend, closure: h.closure, temporal: { dt, state: temporal[side] } })
    // Apply h.wristGoal, h.elbow, h.pole, and handState.matrices to your rig!
  }
}
```

### 2. Three.js Integration Adapter

```js
import * as THREE from 'three'
import { Vec3, Quat, setRigChestPose, solveBilateralHandHold } from 'continuum-grasp'

const toCGVec3 = v => new Vec3(v.x, v.y, v.z)
const toCGQuat = q => new Quat(q.x, q.y, q.z, q.w)
const writeMat4ToThree = (cgMat, threeMat) => threeMat.fromArray(cgMat.e)

// Sync chest SE(3) pose from any THREE.SkinnedMesh bone (standing, seated, supine, prone)
const chestPos = new THREE.Vector3(), chestQuat = new THREE.Quaternion()
chestBone.getWorldPosition(chestPos)
chestBone.getWorldQuaternion(chestQuat)
setRigChestPose(cgRig, toCGVec3(chestPos), toCGQuat(chestQuat))

// Bilateral hand-holding or finger interlocking between two Three.js characters
const hold = solveBilateralHandHold(cgRigA, handRigA, cgRigB, handRigB, {
  mode: 'finger_interlock',
  temporal: { dt, state: holdTemporal }
})
wristTargetA.position.set(hold.armA.wristReached.x, hold.armA.wristReached.y, hold.armA.wristReached.z)
wristTargetB.position.set(hold.armB.wristReached.x, hold.armB.wristReached.y, hold.armB.wristReached.z)
```

### 3. Babylon.js Integration Adapter

```js
import { Vector3, Quaternion, Matrix } from '@babylonjs/core'
import { Vec3, Quat, setRigChestPose, computeDomeContactPose } from 'continuum-grasp'

// Convert Babylon left-handed space -> right-handed continuum-grasp (flip Z on input & output)
const b2cgVec = v => new Vec3(v.x, v.y, -v.z)
const cg2bVec = v => new Vector3(v.x, v.y, -v.z)
const b2cgQuat = q => new Quat(-q.x, -q.y, q.z, q.w)

setRigChestPose(cgRig, b2cgVec(chestNode.absolutePosition), b2cgQuat(chestNode.absoluteRotationQuaternion))
const patPose = computeDomeContactPose(cgRig, 'R', headDome, { pattern: 'pat', phase, temporal })
ikTargetNode.position.copyFrom(cg2bVec(patPose.wristGoal))
poleTargetNode.position.copyFrom(cg2bVec(patPose.pole))
```

### 4. Blender Python (`bpy`) Porting Pattern

All solver stages use pure scalar + 3-vector arithmetic (no browser or DOM APIs), making direct porting to `mathutils.Vector` / `mathutils.Quaternion` / `mathutils.Matrix` straightforward:

```python
# Blender Rigify / ARP pose-bone bridge (Z-up -> Y-up axis swap: (x, z, -y))
import mathutils as mu

def blender_to_cg(v: mu.Vector) -> tuple[float, float, float]:
    return (v.x, v.z, -v.y)

def apply_phalanx_turn(pose_bone, pivot_world, axis_world, angle_rad):
    q_delta = mu.Quaternion(axis_world, angle_rad)
    m_turn = mu.Matrix.Translation(pivot_world) @ q_delta.to_matrix().to_4x4() @ mu.Matrix.Translation(-pivot_world)
    pose_bone.matrix = m_turn @ pose_bone.matrix
```

### 5. Unity C# (`Unity.Mathematics` / `Burst`) Porting Pattern

`continuum-grasp`'s zero-allocation scratch design maps 1:1 to `Unity.Mathematics` (`float3`, `quaternion`, `float4x4`) inside an `IAnimationJob` (`AnimationScriptPlayable`) with `[BurstCompile]`:

```csharp
// Burst-compatible quadratic soft-barrier & bounded angular-velocity filter
static float SoftSkinBarrier(float def) => def > 0f ? def * (35f + def * 48000f) : 0f;

static float SmoothJointAngle(float cur, float target, float dt, float maxRate, float gain) {
    float alpha = 1f - math.exp(-gain * dt);
    float maxStep = maxRate * dt;
    return cur + math.clamp((target - cur) * alpha, -maxStep, maxStep);
}
```

---

## License

MIT License — completely asset-free, engine-agnostic reference implementation and benchmark suite.

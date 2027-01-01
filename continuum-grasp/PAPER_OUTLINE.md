# ContinuumGrasp: Real-Time Persistent Grasp Maintenance on Parametric and Deformable Continuous Surfaces

**Target Venues:** ACM SIGGRAPH / Eurographics Symposium on Computer Animation (SCA), ACM Motion, Interaction and Games (MIG), or SIGGRAPH Technical Communications.

---

## Abstract

Maintaining continuous, anatomically plausible hand contact on parametric and deformable continuous surfaces—while characters walk, recline, turn, slide along railings or limbs, cup curved soft surfaces, or hold hands—remains a persistent gap in real-time character animation. Data-driven grasp synthesis methods typically solve static pose snapshots and suffer from inter-frame popping or thumb-opposition collapse during continuous movement, whereas full nonlinear elastodynamic contact solvers exceed interactive 60 Hz budgets for articulated multi-actor rigs. We present **ContinuumGrasp**, an engine-agnostic, real-time analytical framework for persistent grasp and soft-contact maintenance on parametric and deformable continuous surfaces across spatial and postural transitions. Our formulation unifies cylindrical, elliptical-limb, curved-dome, and bilateral hand-holding contacts under a single `ContactTarget` + `BoundaryWall` representation; localizes ergonomic clavicle–arm inverse kinematics and polar wrist optimization into the actor's live $\mathrm{SE}(3)$ chest frame; stabilizes discrete handoffs and palm-flip regrasps via a hysteresis-debounced finite-state machine; and resolves 15-DOF finger articulation through sequential circle-chord polygon closure coupled with a handedness-invariant 2-DOF carpometacarpal (CMC) thumb opposition + 1-DOF anatomical flexion-hinge solver guarded by a quadratic soft-barrier and barrier-respecting local trust-region temporal filter. Across both a multi-character WebGL testbed (supporting standing, seated, supine, side-lying, and prone postures) and a 9,600-frame zero-dependency Node.js benchmark, ContinuumGrasp runs in **0.05–0.96 ms/frame** at 60 Hz, achieves **0 state flickers**, keeps steady penetration within **0.0–3.1 mm**, reduces RMS joint velocity jitter by **2.6×** over hard-clip projection, and increases cylindrical thumb enclosure by **+58°** over fixed-cap hinge baselines.

---

## 1. Introduction

Real-time interactive characters in games, virtual reality, robotics teleoperation, and virtual cinematography must frequently sustain physical hand contact across **continuous spatial transitions**:
1. **Environmental sliding with physical stops** (e.g., sliding a hand along a stair handrail bounded by vertical support posts, smoothly handing off between left and right hands as the character walks past).
2. **Inter-character limb and surface contact under arbitrary $\mathrm{SE}(3)$ postures** (e.g., gripping a partner's forearm or upper arm bounded by the axilla/ribcage fold, patting a curved head crown, or cupping a compliant cushion while standing, seated, supine, side-lying, or prone).
3. **Bilateral symmetric coupling** (e.g., two walking characters holding hands palm-to-palm or with interlocking fingers while their torsos sway independently).
4. **Multi-hand / multi-actor manipulation of compliant cylindrical structures** (e.g., two hands sliding along an elastic tube with non-colliding axial separation, localized radial compression, and longitudinal traction).

Existing real-time animation stacks struggle at the seam between *global posture kinematics* and *local anatomical finger contact*. Specifically, we identify four recurring failure modes in production rigs:
- **Discrete-mode chattering:** Greedy per-frame hand selection oscillates rapidly near the sagittal symmetry plane ($x_{\text{chest}} \approx 0$) or reach limits, causing high-frequency hand flickering and centimeter-scale wrist teleportation.
- **Thumb opposition collapse ("thumbs-up" defect):** Legacy 1-DOF cylinder-wrapping solvers bend the thumb around a palm-fixed hinge without 2-DOF CMC palmar abduction and metacarpal pronation roll, leaving the thumb extending straight along the target axis instead of forming a closed oppositional ring.
- **Non-convex barrier tunneling:** Global 1D joint-angle sweeps over a non-convex penetration barrier can hop between disconnected collision-free basins in a single frame; naive post-hoc temporal smoothing then interpolates the phalanx *straight through* the obstacle between basins.
- **World-vertical posture lock:** Heuristic elbow poles and forearm comfort terms anchored to world $+Y$ invert or over-twist arms when the actor transitions to supine, side-lying, or prone orientations.

### Contributions
1. **Universal `ContactTarget` & `BoundaryWall` Abstraction (§3.1):** A compact geometric representation unifying rigid/compliant cylinders, elliptical limbs, curved domes, and bilateral hand-holding anchors with dynamic stop-plane safe-slide bounds $[u_{\min}^{\text{safe}}, u_{\max}^{\text{safe}}]$.
2. **$\mathrm{SE}(3)$ Chest-Frame Ergonomic Clavicle–Arm IK & Hysteresis FSM (§3.2):** Posture-agnostic clavicle elevation/protraction, 2-pass asymmetric oblique handshake IK with 3D segment-to-capsule torso avoidance, and a 5-state debounced transition FSM (`RELEASED`, `APPROACH`, `GRASPED`, `HANDOFF`, `REGRASP_FLIP`).
3. **Handedness-Invariant Anatomical Hand Solver with Trust-Region Barrier (§3.3):** Four-finger sequential circle-chord closure + 2-DOF CMC thumb opposition + strictly 1-DOF anatomical MCP/IP flexion hinge + local trust-region quadratic barrier eliminating both barrier tunneling and Z-kink hyperextension.
4. **Unified Curved-Dome Contact & Bilateral Hand-Holding Coupling (§3.4–§3.5):** Boltzmann softmin surface-patch anchoring with a 13-point palm-patch SDF guard, symmetric reach-weighted bilateral midpoint $H_{\text{mid}}$ with half-pitch finger interlocking, and hard non-colliding dual-hand / multi-actor axial separation coupled to compliant-tube deformation.

---

## 2. Related Work

| Method | Contact Domain | Temporal Continuity | Anatomical Thumb CMC+1-DOF | $\mathrm{SE}(3)$ Multi-Posture | Multi-Hand / Bilateral | Real-Time Cost (60 Hz) | Key Limitation Addressed by ContinuumGrasp |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Ho et al. (2010)** *Interaction Mesh* | Full-body spatial relationship retargeting | Global Laplacian mesh preservation | No explicit digit SDF / CMC | Yes (pose adaptation) | Multi-actor spatial topology | Interactive (ms–tens of ms) | Preserves global spatial topology but lacks local phalanx non-penetration, thumb opposition, and sliding end-stops. |
| **Ye & Liu (2012)** *Contact Sampling* | Detailed single-hand object manipulation | Trajectory optimization over contact samples | High-DOF hand optimization | Object-frame | Single hand | Offline (seconds–minutes) | Produces rich manipulation poses offline, not suited for zero-latency interactive continuous sliding or live handoffs. |
| **Macklin et al. (2016)** *XPBD* | Compliant constrained rigid/soft dynamics | Sub-stepped position-based integration | General constraints (no hand ergonomics) | Yes (3D physics) | General multi-body | Real-time (sub-ms to ms) | Physically general but requires authored compliance rigs and does not solve ergonomic arm-side switching, palm-flip regrasps, or thumb opposition kinematics. |
| **Ratliff et al. (2018)** *RMP* | Continuous reactive motion policies | $C^1$ acceleration-level policy blending | Typically robot end-effector / gripper | Yes (Riemannian metrics) | Multi-arm feasible | Real-time (robotics) | Strong reactive obstacle avoidance, but lacks human skeletal clavicle rhythm, discrete handoff/flip FSM, and 15-DOF anatomical finger-pad closure. |
| **Li et al. (2020)** *IPC* | Intersection-free large-deformation elastodynamics | Guaranteed intersection-free barrier time-stepping | Mesh-level (not ergonomic IK) | Yes (3D FEM) | General multi-body | Offline / heavy GPU (tens of ms–seconds) | Gold-standard barrier formulation inspiring our quadratic soft-barrier; far too expensive for interactive multi-character CPU/WebGL skeletal animation. |
| **Grady et al. (2021)** *ContactOpt* | Learning-based grasp refinement via target contact maps | Per-frame static optimization | Learned MANO pose refinement | Object-centric | Single hand | ~100 ms–seconds/grasp | Excels at static rigid-object grasp refinement from noisy estimates, but does not maintain continuous sliding, bilateral hand-holding, or live L↔R handoffs. |
| **ContinuumGrasp (Ours)** | Cylinders, Elliptical Limbs, Curved Domes, Bilateral Hands, Compliant Tubes | Hysteresis FSM + Local Trust-Region + Bounded Velocity Filter | **2-DOF CMC + 1-DOF Anatomical Hinge** | **$\mathrm{SE}(3)$ Chest-Frame + 3D Capsules** | **Dual-Hand, Multi-Actor & Bilateral $H_{\text{mid}}$** | **0.05–0.96 ms/frame (CPU JS)** | Unifies posture-agnostic ergonomics, discrete transitions, anatomical finger closure, and soft compliance in $<1\text{ ms}$. |

---

## 3. Method

### 3.1 Universal `ContactTarget` & `BoundaryWall` Representation

Every graspable or touchable structure is represented by a normalized world-space `ContactTarget` tuple $\mathcal{T} = (\text{primitive}, \mathcal{G}, \mathcal{W}, \kappa, f_{\text{fixed}})$ with $\text{primitive} \in \{\texttt{cylinder}, \texttt{elliptical\_cylinder}, \texttt{dome}, \texttt{bilateral\_hand}\}$, stiffness $\kappa$, rigidity flag $f_{\text{fixed}}$, and a set of oriented half-space boundary walls $\mathcal{W} = \{(\mathbf{p}_i, \hat{\mathbf{n}}_i, m_i, s_i)\}$ representing rigid posts (handrail ends) or anatomical creases (axilla/ribcage, chin/clavicle, pelvic fold).

1. **Elliptical Cross-Section Distance:** For an elliptical limb with centerline $(\mathbf{r}_0, \hat{\mathbf{a}})$, cross-section basis $(\hat{\mathbf{u}}, \hat{\mathbf{v}})$, and semi-axes $(R_x, R_y)$, the directional surface radius at query point $\mathbf{x}$ with radial projection $(c_u, c_v) = (\mathbf{r}_\perp \cdot \hat{\mathbf{u}}, \mathbf{r}_\perp \cdot \hat{\mathbf{v}}) / \|\mathbf{r}_\perp\|$ is:
   $$R_{\text{eff}}(\mathbf{x}) = \left( \left(\frac{c_u}{R_x}\right)^2 + \left(\frac{c_v}{R_y}\right)^2 \right)^{-1/2}, \qquad d_{\text{cyl}}(\mathbf{x}) = \|\mathbf{r}_\perp\| - R_{\text{eff}}(\mathbf{x}).$$

2. **Dynamic Safe Slide Interval & $C^1$ Soft-Stop Deceleration:** Given hand axial span $w_h$ and thumb overhang $o_t$ (half-footprint $h_e = \frac{1}{2}w_h + o_t$), each boundary wall $(\mathbf{p}_i, \hat{\mathbf{n}}_i, m_i)$ with $|\hat{\mathbf{a}} \cdot \hat{\mathbf{n}}_i| \ge 0.20$ projects onto the normalized centerline parameter $u \in [0, 1]$ of length $L$:
   $$u_i = \frac{h_e + m_i - (\mathbf{r}_0 - \mathbf{p}_i)\cdot \hat{\mathbf{n}}_i}{L\,(\hat{\mathbf{a}} \cdot \hat{\mathbf{n}}_i)},$$
   updating $u_{\min}^{\text{safe}} \leftarrow \max(u_{\min}^{\text{safe}}, u_i)$ when $\hat{\mathbf{a}} \cdot \hat{\mathbf{n}}_i > 0$ and $u_{\max}^{\text{safe}} \leftarrow \min(u_{\max}^{\text{safe}}, u_i)$ when $\hat{\mathbf{a}} \cdot \hat{\mathbf{n}}_i < 0$. Near either limit (knee $\delta_u$), desired travel $u_{\text{des}}$ decelerates smoothly via a hyperbolic tangent soft-clamp:
   $$u_{\text{safe}} = u_{\min}^{\text{safe}} + \delta_u \Big(1 - \tanh\!\Big(2.2\,\mathrm{clamp}\!\Big(\frac{u_{\min}^{\text{safe}} + \delta_u - u_{\text{des}}}{2.5\,\delta_u}, 0, 1\Big)\Big)\Big)$$
   (and symmetrically at $u_{\max}^{\text{safe}}$), preventing abrupt velocity discontinuities against posts or body creases.

3. **Boundary Wall Barrier:** Any phalanx point $\mathbf{x}$ of capsule radius $r_{\text{pad}}$ incurs a smooth quadratic wall penalty when signed height $h_i(\mathbf{x}) = (\mathbf{x} - \mathbf{p}_i)\cdot \hat{\mathbf{n}}_i < r_{\text{pad}} - m_i$:
   $$\Phi_{\text{wall}}(\mathbf{x}) = \sum_{i} s_i\,\max\!\big(0,\, r_{\text{pad}} - m_i - h_i(\mathbf{x})\big)\Big(45 + 48000\,\max\!\big(0,\, r_{\text{pad}} - m_i - h_i(\mathbf{x})\big)\Big).$$

---

### 3.2 $\mathrm{SE}(3)$ Chest-Frame Ergonomic Clavicle–Arm IK & Hysteresis FSM

#### Live $\mathrm{SE}(3)$ Chest Frame & Clavicle Rhythm
From the actor's live chest transform $\mathbf{T}_{\text{chest}} \in \mathrm{SE}(3)$, we extract an orthonormal right-handed frame $\mathcal{F}_{\text{chest}} = (\mathbf{o}_c, \hat{\mathbf{x}}_c, \hat{\mathbf{y}}_c, \hat{\mathbf{z}}_c, \mathbf{q}_c)$ via Gram–Schmidt orthogonalization. Given target world position $\mathbf{p}_t$, the relative direction $\hat{\mathbf{d}}_{\text{loc}} = \mathbf{q}_c^{-1}(\mathbf{p}_t - \mathbf{p}_{\text{GH}})/\|\mathbf{p}_t - \mathbf{p}_{\text{GH}}\|$ and reach fraction $\rho = \|\mathbf{p}_t - \mathbf{p}_{\text{GH}}\|/(l_1 + l_2)$ drive scapulohumeral elevation $\theta_{\text{elev}} \in [-9.5^\circ, 22^\circ]$ and protraction $\theta_{\text{prot}} \in [-8^\circ, 29^\circ]$ about the sternoclavicular (SC) pivot $\mathbf{p}_{\text{SC}}$:
$$\mathbf{q}_{\text{clav}} = \mathbf{q}_c\,\mathbf{R}_y(-\sigma\,\theta_{\text{prot}})\,\mathbf{R}_z(\sigma\,\theta_{\text{elev}})\,\mathbf{q}_c^{-1}, \qquad \mathbf{p}_{\text{GH}}^{\text{live}} = \mathbf{p}_{\text{SC}} + \mathbf{q}_{\text{clav}}\,(\mathbf{p}_{\text{GH}} - \mathbf{p}_{\text{SC}}),$$
where $\sigma = +1$ for left (`L`) and $-1$ for right (`R`).

#### 2-Pass Oblique Handshake Arm IK & 3D Torso Capsule Avoidance
To seat a cylinder of radius $R$ cleanly inside the distal palmar crease without wrist kinking, we compute radius-adaptive seating offsets $(\Delta_n, \lambda_f)$ and execute a 2-pass analytical IK solve:
- **Pass 0 (Perpendicular Estimate):** $\hat{\mathbf{f}}_\perp = \sigma\,\mathrm{normalize}(\hat{\mathbf{n}} \times \hat{\mathbf{a}}_{\text{eff}})$ places a nominal wrist position $\mathbf{w}_0$, solved via 2-bone analytical IK using a **chest-localized elbow pole** $\hat{\mathbf{p}}_{\text{elbow}} = \mathbf{q}_c\,\mathrm{normalize}(\text{clamp}(0.56\sigma - 0.32 f_x^{\text{loc}}), \text{clamp}(-0.46 - 0.32 f_y^{\text{loc}}), \text{clamp}(-0.32 - 0.28 f_z^{\text{loc}}))$.
- **Pass 1 (Asymmetric Oblique Tilt):** From the Pass-0 incoming forearm direction $\hat{\mathbf{d}}_{\text{fa}}$, we project the natural handshake obliquity inside the palm tangent plane $\{\hat{\mathbf{f}}_\perp, \hat{\mathbf{a}}_{\text{eff}}\}$ with anatomically asymmetric ulnar/radial bounds $\psi \in [-0.14, +0.48]\,\text{rad}$ ($[-8^\circ, +27.5^\circ]$):
  $$\hat{\mathbf{f}} = \cos\psi\,\hat{\mathbf{f}}_\perp + \sin\psi\,\hat{\mathbf{a}}_{\text{eff}}, \qquad \mathbf{w} = \mathbf{c} + (R + \Delta_n + r_{\text{pad}})\,\hat{\mathbf{n}} - (L_{\text{palm}}\,\lambda_f)\,\hat{\mathbf{f}}.$$
- **True 3D Capsule Clearance:** Both upper-arm $(\mathbf{p}_{\text{GH}}^{\text{live}}, \mathbf{e})$ and forearm $(\mathbf{e}, \mathbf{w})$ segments are tested against partner/self torso 3D capsules via exact Ericson (2004, §5.1.9) segment-to-segment distance, smoothly flaring $\hat{\mathbf{p}}_{\text{elbow}}$ outward whenever clearance drops below $45\text{ mm}$—remaining valid for horizontal supine, side-lying, and prone orientations where XZ-only checks fail.

#### Polar Ergonomic Optimization & Hysteresis Transition FSM
For each hand side $s \in \{\text{L}, \text{R}\}$ and axial polarity $f \in \{+1, -1\}$, we evaluate a 36-step coarse polar sweep over roll $\phi \in [-\pi, \pi)$ followed by 6 iterations of golden-section refinement maximizing:
$$J(s, f, \phi) = 1.0 + J_{\text{align}}(\hat{\mathbf{d}}_{\text{fa}}\cdot\hat{\mathbf{f}}) + J_{\text{reach}}(\rho) + J_{\text{chest}}(\mathbf{T}_{\text{chest}}^{-1}\mathbf{c}, \mathbf{T}_{\text{chest}}^{-1}\mathbf{w}, \mathbf{T}_{\text{chest}}^{-1}\mathbf{e}) + J_{\text{twist}} + J_{\text{palmUp}} + J_{\text{cont}}(f, \phi).$$
Discrete transitions are governed by a 5-state FSM (`RELEASED`, `APPROACH`, `GRASPED`, `HANDOFF`, `REGRASP_FLIP`) with three anti-chatter mechanisms:
1. **Oscillation-immune reach evaluation** against a static reference station (decoupling reachability from stroke or elastic-rebound motion) with a wide engage/release hysteresis deadband ($\rho_{\text{engage}} < 1.005$ vs $\rho_{\text{release}} > 1.045$, debounced for $0.22\text{ s}$ + $0.50\text{ s}$ re-engage cooldown).
2. **Dual-hand overlap `HANDOFF` ($1.15\text{ s}$):** Incoming hand approaches with radial/axial clearance (`+42 mm`, `+24 mm`), closes around the target, and only after catch ($p > 0.50$) does the outgoing hand open and retract.
3. **3-phase open-air `REGRASP_FLIP` ($1.05\text{ s}$):** Triggered when opposite polarity beats current polarity by $> 0.14$ for $0.24\text{ s}$ or roll delta exceeds $110^\circ$; opens and pulls back ($p \in [0, 0.32)$), rotates safely in clear space ($p \in [0.32, 0.70)$), and re-closes ($p \in [0.70, 1]$).

---

### 3.3 1-DOF Anatomical Thumb Hinge & Quadratic-Barrier Temporal Finger Solver

We solve the 5 digits in two coupled passes so the thumb closes naturally onto the live wrapped index finger:

1. **Pass 1 — Four Fingers Sequential Circle-Chord Closure:** For each digit $d \in \{1..4\}$ and phalanx $j \in \{0, 1, 2\}$ of length $L_{d,j}$ and capsule radius $r_{d,j}$, the joint rotates about a per-digit hinge $\hat{\mathbf{h}}_d = \mathrm{normalize}((1 - \beta_d)\hat{\mathbf{h}}_{\text{palm}} + \beta_d \hat{\mathbf{a}}_{\text{aligned}})$ ($\beta_d \in [0.38, 0.78]$ so ulnar fingers remain tight under oblique wrists). The target distal joint position lies on the circumscribed circle-chord polygon of radius $R_{\text{end}} = \sqrt{R_{\text{mid}}^2 + (0.36 L_{d,j})^2}$ at cumulative polar angle:
   $$\theta_{d,j}^{\star} = \theta_{d,j-1} + 2\arcsin\!\Big(\mathrm{clamp}\Big(\frac{L_{d,j}}{2 R_{\text{end}}}, 0.14, 0.96\Big)\Big)\cdot \gamma_{\text{curl}}\cdot \gamma_{\text{C-clamp}}(R),$$
   where $\gamma_{\text{C-clamp}}(R)$ smoothly adapts thick targets ($R > 32\text{ mm}$) from full ring-wrap to an open C-clamp without over-curling into the core.

2. **Pass 2 — Handedness-Invariant Thumb (2-DOF CMC + 1-DOF MCP/IP + Distal Roll):**
   Before posing, we cache the anatomical thumb pad normal $\hat{\mathbf{p}}_{\text{loc}}$ and nail normal $\hat{\mathbf{n}}_{\text{loc}}$ in `thumb.01` local coordinates so all subsequent geometry is strictly mirror-invariant between `L` and `R`:
   - **Stage A (2-DOF CMC Opposition):** First abducts `thumb.01` about $\hat{\mathbf{a}}_{\text{opp}} = \mathrm{normalize}(\hat{\mathbf{d}}_{\text{mc}} \times \hat{\mathbf{d}}_{\text{goal}})$ toward the $-\hat{\mathbf{F}}$ oppositional quadrant aligned axially with the live wrapped index PIP, then applies pronation roll $\alpha_{\text{pron}} \in [-0.85, +0.85]\,\text{rad}$ about the live metacarpal axis $\hat{\mathbf{d}}_{\text{mc}}^{\text{live}}$ to orient the thumb pad inward toward the cylinder.
   - **Stage B (Strictly 1-DOF Anatomical MCP & IP Flexion):** Rotates `thumb.02` ($j=1$) and `thumb.03` ($j=2$) strictly about the anatomical flexion hinge $\hat{\mathbf{h}}_{\text{anat}} = \mathrm{normalize}(\hat{\mathbf{d}}_{\text{seg}} \times \hat{\mathbf{p}}_{\text{live}})$ (with $\le 12\%$ smooth geometric blend on MCP only), making Z-kinks and lateral dislocation geometrically impossible.
   - **Stage C (Adaptive Oblique Pad Polish):** Applies a small distal roll ($\le 12.5^\circ$) about the distal bone axis with zero tip position shift so the thumb nail rests at a natural $32^\circ\text{–}52^\circ$ oblique contact angle.

3. **Quadratic Soft-Barrier & Barrier-Respecting Local Trust-Region Filter:**
   Each 1D joint optimization minimizes endpoint tracking, radial conformity, distal look-ahead clearance, wall barrier, quadratic temporal continuity, and a $C^1$ quadratic skin-contact barrier:
   $$\Phi_{\text{skin}}(\delta) = \begin{cases} \delta\,(35 + 48000\,\delta), & \delta > 0, \\ 0, & \delta \le 0, \end{cases}$$
   where $\delta = (R_{\text{eff}}(\mathbf{x}) + r_{\text{pad}}) - \|\mathbf{r}_\perp(\mathbf{x})\|$. Crucially, whenever a previous joint angle $\theta_{t-1}$ exists, we restrict the coarse sweep to a **local trust-region window** $[\theta_{t-1} - \Delta_{\text{tr}}, \theta_{t-1} + \Delta_{\text{tr}}]$ ($\Delta_{\text{tr}} \in [0.35, 0.40]\,\text{rad}$) before 4-iteration golden-section refinement, followed by a bounded angular-velocity exponential filter:
   $$\theta_t = \theta_{t-1} + \mathrm{clamp}\!\Big((\theta_t^\star - \theta_{t-1})(1 - e^{-g\Delta t}),\, -\omega_{\max}\Delta t,\, +\omega_{\max}\Delta t\Big).$$
   **Why the local trust region matters:** On thick elliptical limbs, a global 1D sweep can jump over a non-convex barrier hill into a disconnected angle basin; linear temporal smoothing then drags the phalanx straight through the cylinder interior. Constraining the warm-started search to the connected collision-free trust region eliminated barrier-tunneling penetration completely (reducing worst-case elliptical-limb penetration from `26.5 mm` to `3.1 mm` while also cutting search evaluations by ~40%).

---

### 3.4 Unified Dome-Surface Contact & Bilateral Hand-Holding Coupling

#### Curved-Dome Surface Contact (Head-Pat, Soft Cushion Cupping, Curved Knobs)
For a dome target $(\mathbf{c}_d, \hat{\mathbf{n}}_d, R_d, \text{offset}, \text{softness})$, we avoid discrete grid hopping on the spherical surface by computing a **Boltzmann softmin** over a candidate patch of elevations $\theta_e \in \{10^\circ, 22^\circ, 34^\circ\}$, azimuths $\theta_a \in [-38^\circ, +28^\circ]$, and elbow pole depths $p_z \in \{-0.15, 0.24\}$:
$$w_k = \exp\!\left(-\frac{C_k - \min_j C_j}{T}\right), \quad T = 5.5, \qquad (\bar{\theta}_e, \bar{\theta}_a, \bar{p}_z) = \frac{\sum_k w_k (\theta_{e,k}, \theta_{a,k}, p_{z,k})}{\sum_k w_k},$$
where $C_k$ penalizes swing–twist wrist flexion/pronation limits, reach stretch, and off-apex drift. This guarantees $C^\infty$ smooth anchor adaptation as either character moves. Tangential trajectory patterns (`circle`, `figure8`, `glide`, `pat`, `cup_squeeze`) evolve in the local tangent plane $\perp \hat{\mathbf{n}}_{\text{dome}}$, followed by a post-smoothing **13-point palm-patch SDF guard** (sampling center pad, 4 cardinal points, 4 diagonals, 3 distal MCP ridge points, and 2 palm-heel points) guaranteeing zero negative palm clearance (`minPalmClr = +1.4 mm`). Fingers and thumb then drape naturally over the dome SDF using the same quadratic barrier and 1-DOF anatomical thumb hinge.

#### Bilateral Hand-Holding & Finger-Interlocking Coupling
For two actors $(A, s_A)$ and $(B, s_B)$ holding hands, we compute a dynamic reach-weighted bilateral midpoint anchor $H_{\text{mid}}$:
$$w_A = \frac{L_{\text{arm},A}}{L_{\text{arm},A} + L_{\text{arm},B}}, \qquad \mathbf{H}_{\text{mid}} = (1 - w_A)\,\mathbf{p}_{\text{nat},A} + w_A\,\mathbf{p}_{\text{nat},B} + \Delta\mathbf{s}_{\text{sway}},$$
clamped smoothly into the intersection of both reachable shoulder spheres. Opposing back-of-hand normals satisfy $\hat{\mathbf{n}}_B = -\hat{\mathbf{n}}_A$ along the inter-shoulder axis, with shared clasp axis $\hat{\mathbf{a}}_{\text{hold}} \perp \hat{\mathbf{n}}_A$:
- **`palm_hold`:** Palms seat at $\mathbf{H}_{\text{mid}} \pm (\frac{1}{2}t_{\text{palm}} + 2.5\text{ mm})\hat{\mathbf{n}}_A$ with opposing forward vectors so each actor's fingers curl cleanly around the partner's dorsal metacarpals.
- **`finger_interlock`:** Adds opposing half-pitch lateral stagger $\pm \frac{1}{4}p_{\text{finger}}\,\hat{\mathbf{a}}_{\text{hold}}$ (total relative inter-digital offset $= \frac{1}{2}p_{\text{finger}}$) combined with gentle MCP fan splay, ensuring opposing phalanges interdigitate with positive 3D segment clearance (`minFingerClr = +6.9 mm`, `0.00 mm` clip).

---

### 3.5 Multi-Hand / Multi-Actor Separation & Soft-Tissue Compliance

When two hands (single-actor `dual_hand` or two-character `multi_actor`) operate simultaneously on a cylindrical target of length $L$:
1. **Non-Crossing Assignment:** In single-actor dual-hand mode, candidate assignments `RL` (upper=R, lower=L) and `LR` (upper=L, lower=R) are scored in chest-local space with an explicit forearm-crossing penalty (`-0.45`) and `0.32 s` hysteresis debounce.
2. **Hard Non-Colliding Axial Separation Guard:** Minimum center-to-center axial gap $g_{\min} = (w_h + m_{\text{gap}})/L$ is enforced via a quadratic deceleration cushion on $[g_{\min}, g_{\min} + 0.025]$ followed by a non-negotiable priority-weighted clamp guaranteeing $u_{\text{upper}} - u_{\text{lower}} \ge g_{\min}$ on every frame (`gapViol = 0`).
3. **Elastic Bending & Soft-Tissue Compliance:** For compliant cylindrical targets, centerline kinematics blend an 80% base-pivot rotation with a 20% distributed constant-curvature arc driven by damped rest/hand springs ($k_{\text{rest}} = 52\kappa$, $k_{\text{hand}} = 640 w$), while each active grip ring applies a localized Gaussian radial indentation with volume-preserving peripheral bulge and Coulomb–viscous longitudinal traction:
   $$\Delta r(u) = \sum_{m \in \{1,2\}} s_m\left(-0.0028\,e^{-2.3\,d_m^2} + 0.0011\,e^{-3.8\,(|d_m|-1.22)^2}\right), \quad d_m = \frac{u - u_m}{0.19}.$$
   Posture-dependent gravity bias projects world gravity into the target's parent frame so compliant structures drape naturally across standing, seated, supine, side-lying, and prone postures.

---

## 4. Evaluation & Ablation Plan

We evaluate ContinuumGrasp on two complementary testbeds:
1. **Standalone Engine-Agnostic Node.js Benchmark (`bench/benchmark.mjs`):** 9,600 frames total at 60 Hz (`dt = 16.67 ms`) in pure ES-module JavaScript (Node v22.22.2, zero external dependencies), measuring wall-clock runtime (`ms/frame`), peak penetration (`maxClipMm`), peak joint angular step (`maxJointJumpDeg`), flicker counts, and geometric invariant violations.
2. **Full-Rig Real-Time WebGL / Three.js Character Testbed:** 113-bone skinned humanoid rigs (both Rigify and Auto-Rig Pro topologies) verified via automated headless Chromium Playwright suites across single-hand, dual-hand, multi-actor (3-character 3D capsule collision), 5 full-body postures (`stand`, `sit`, `supine`, `side_lying`, `prone_arch`), and 12 `ContactTarget` categories.

### 4.1 Standalone Benchmark Results (Reproducible via `node bench/benchmark.mjs`)

| Scenario (1,200 frames @ 60 Hz) | ms/frame | Max Clip (mm) | Max Joint Jump (°/f) | Flickers | Invariant & Quality Metrics |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Handrail Slide + Post Stops | 0.903 | 1.26 | 4.97 | 0 | `handoffs=1`, `postViol=0`, mean `enc=206°` |
| Elliptical Limb + Axilla Stop ($\mathrm{SE}(3)$) | 0.223 | 3.12 | 4.01 | 0 | `uSafe=[0.28, 0.90]`, `wallViol=0` |
| Bilateral Hold + Finger Interlock | 0.053 | 0.00 | 1.33 | 0 | `symErr<=4.9 mm`, `minFingerClr=6.9 mm` |
| Dome Pat & Compliant Cup | 0.265 | 0.00 | 1.48 | 0 | `minPalmClr=1.4 mm` |
| Dual-Hand Elastic Tube | 0.957 | 3.03 | 4.20 | 0 | `minGap=68.5 mm`, `gapViol=0`, `squish=2.8 mm` |

### 4.2 Quantitative Ablation Studies (1,200 frames/variant @ 60 Hz)

| Study | Variant | ms/frame | Max Clip (mm) | Max Jump / Switches | Primary Finding |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **A1: Barrier & Temporal Filter** | Hard-Clip (No Temporal Filter) | 0.197 | 0.00 | `13.85°` max / `6.45°` RMS | Severe per-frame finger chatter under radius/pose perturbation |
| **A1: Barrier & Temporal Filter** | **Ours (Quadratic Barrier + Trust-Region + Bounded Filter)** | **0.167** | **1.33** | **`5.86°` max / `2.50°` RMS** | **2.6× lower RMS jitter**, **2.4× lower peak jump**, faster runtime |
| **A2: Transition Stability** | Greedy Per-Frame Hand Selection | 0.210 | — | `165` switches / `131` flickers | `16.4 mm` peak wrist jump oscillating across symmetry plane |
| **A2: Transition Stability** | **Ours (Hysteresis + Debounce FSM)** | **0.601** | — | **`0` switches / `0` flickers** | **100% flicker elimination**, **6.3× smaller peak wrist delta** (`2.6 mm`) |
| **A3: Anatomical Thumb** | Legacy Fixed-Cap 1-DOF Thumb | — | 0.00 | — | `209°` enclosure, `26.88 mm` floating tip gap (`35.3°` polar) |
| **A3: Anatomical Thumb** | **Ours (2-DOF CMC + 1-DOF Hinge)** | — | **0.00** | — | **`267°` enclosure (`+58°`)**, `1.13 mm` flush pad (`174.5°` polar) |

### 4.3 Full-Rig Multi-Actor & Multi-Posture Testbed Verification Summary

In our live 113-bone skinned Three.js testbed (2 distinct skeletal standards: Rigify `1.632 m` and ARP `1.617–1.715 m`, verified across Playwright E2E and unit test suites with 0 runtime errors):
- **Dual-Hand & Multi-Actor Separation:** Independent upper/lower strokes maintained `handGap = 66.5–81.3 mm >= minGap`, forearm alignment `faDot = 0.93–0.98`, steady finger clip `0.0–3.1 mm` (Rigify) and `0.0–4.5 mm` (compact ARP), and 3-character capsule separation `bodyDistAB = 440 mm` with `0 mm` overlap push.
- **Unified Curved-Dome Surface Contact:** Across radii $R \in [21, 95]\,\text{mm}$ (head pat `R=90+12 mm` hair offset, compliant cushion cup `R=62 mm`, curved tip `R=21 mm`), `domeClipMm = 0.0 mm` and `palmClearMm = 1.5–8.0 mm` in both upright and supine $\mathrm{SE}(3)$ postures.
- **Live Anatomical Stop Planes:** Axilla stop adapts dynamically to arm abduction (`armpitInset = 48.5 mm` hanging vs `32.8 mm` abducted); neck chin-tuck shifts `uMaxSafe` dynamically (`0.620 -> 0.523`, `17.3 mm` drop); rigid handrail posts enforce symmetric `74 mm` end clearance (`uSafe = [0.119, 0.881]`).
- **5-Posture $\mathrm{SE}(3)$ Grounding & 3D Collision:** Bone length preservation `< 1 mm`, chest-frame orthonormality error `< 1e-5`, zero floor sink/float across `stand`, `sit`, `supine`, `side_lying` (`85°` roll), and `prone_arch`, with horizontal-vs-upright 3D capsule clearance resolving `74 mm` cleanly (`minClearMm >= 4 mm`).

---

## 5. Discussion, Limitations & Future Work

- **Limitations:** Our analytical 1-DOF finger optimization handles cylindrical, elliptical, dome, and bilateral primitives cleanly in `< 1 ms`, but does not yet synthesize multi-finger in-hand reorientation of arbitrary concave polyhedral meshes (where learned contact priors such as ContactOpt or hybrid SDF grids are complementary). Our soft-tissue compliance uses analytical Gaussian kernels rather than full volumetric FEM (IPC/XPBD), trading volumetric shear fidelity for sub-millisecond interactivity.
- **Future Work:** Extending `ContactTarget` to piecewise-smooth spline capsules (e.g., curved banisters and articulated spines), integrating learned tactile pressure priors for adaptive grip tightness, and releasing compiled WebAssembly / Unity Burst bindings alongside the pure-JS reference core.

---

## References

1. **Ericson, C.** (2004). *Real-Time Collision Detection*. Morgan Kaufmann. (Section 5.1.9: Closest Points of Two Line Segments).
2. **Grady, P., Tang, C., Twigg, C. D., Vo, M., Brahmbhatt, S., & Kemp, C. C.** (2021). ContactOpt: Optimizing Contact to Improve Grasps. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 1471–1481.
3. **Ho, E. S. L., Komura, T., & Tai, C.-L.** (2010). Spatial Relationship Preserving Character Motion Adaptation. *ACM Transactions on Graphics (SIGGRAPH)*, 29(4), Article 33.
4. **Li, M., Ferguson, Z., Schneider, T., Langlois, T., Zorin, D., Panozzo, D., Jiang, C., & Kaufman, D. M.** (2020). Incremental Potential Contact: Intersection- and Inversion-free, Large-Deformation Dynamics. *ACM Transactions on Graphics (SIGGRAPH)*, 39(4), Article 49.
5. **Macklin, M., Müller, M., & Chentanez, N.** (2016). XPBD: Position-Based Simulation of Compliant Constrained Dynamics. *Proceedings of the 9th International Conference on Motion in Games (MIG)*, 49–54.
6. **Ratliff, N. D., Issac, J., Kappler, D., Birchfield, S., & Fox, D.** (2018). Riemannian Motion Policies. *arXiv preprint arXiv:1801.02854*.
7. **Ye, Y., & Liu, C. K.** (2012). Synthesis of Detailed Hand Manipulations Using Contact Sampling. *ACM Transactions on Graphics (SIGGRAPH)*, 31(4), Article 41.

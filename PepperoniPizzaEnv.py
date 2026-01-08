import math
import numpy as np
import time as t
from typing import Tuple, Optional
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap

class PepperoniPizzaEnvYOLO:
    def __init__(self, image_size: int = 480, max_pepperonis: int = 80):
        self.image_size = image_size
        self.max_pepperonis = max_pepperonis
        self.seed = None
        self.num_people = None
        self.max_num_of_steps = 0
        self.current_step = 0
        self.pizza_bbox = None
        self.pizza_axes = None
        self.pepperonis = []
        self.obs = None
        self.rng = None
        self.phase = ""   # "cut" or "assign"
        self.current_reward = 0.0
        self.action_space = None
        self.cut_angles = ()
        self.assigned_slices = ()

    # -----------------------------
    # Pizza & Pepperoni generation
    # -----------------------------
    def _sample_pizza(self):
        S = self.image_size
        base_radius = 0.9 * (S / 2.0)
        scale = 1.0 + self.rng.uniform(-0.05, 0.05)
        a = base_radius * scale
        b = base_radius * scale * (1.0 + self.rng.uniform(-0.05, 0.05))
        cx = S/2.0 + self.rng.uniform(-0.02*S, 0.02*S)
        cy = S/2.0 + self.rng.uniform(-0.02*S, 0.02*S)
        rot = np.deg2rad(self.rng.uniform(-5.0, 5.0))
        bbox = (cx, cy, 2*b, 2*a)
        axes = (a, b, rot)
        return bbox, axes

    def _sample_pepperoni_layout(self, axes: Tuple[float,float,float]):
        a, b, rot = axes
        r_mean = self.rng.uniform(6.0, 26.0)
        num_expected = int(np.clip(int(np.interp(r_mean, [6.0,26.0], [self.max_pepperonis,10]) + self.rng.normal(0,5)), 3, self.max_pepperonis))
        pepperonis = []

        def sample_point_in_ellipse(a_e, b_e):
            u = self.rng.random()
            r = math.sqrt(u)
            theta = self.rng.random() * 2.0 * math.pi
            x = r * math.cos(theta) * a_e
            y = r * math.sin(theta) * b_e
            return x, y

        for i in range(num_expected):
            r = r_mean * (1.0 + self.rng.uniform(-0.30, 0.30))
            r_a = r * (1.0 + self.rng.uniform(-0.05, 0.05))
            r_b = r * (1.0 + self.rng.uniform(-0.05, 0.05))
            local_x, local_y = sample_point_in_ellipse(a, b)
            pepperonis.append({'local_x': local_x, 'local_y': local_y, 'a': r_a, 'b': r_b, 'rot': self.rng.uniform(-np.pi, np.pi)})
        return pepperonis

    def _get_info(self) -> dict:
        return {
            'num_people': self.num_people,
            'num_pepperonis': len(self.pepperonis),
            'max_num_of_steps': self.max_num_of_steps,
            'current_step': self.current_step,
            'phase': self.phase,
            'current_reward': self.current_reward
        }

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """Sample a new pizza episode.
        Args:
            seed: Random seed for reproducible episodes
        Returns:
            tuple: (observation, info) for the initial pizza state
        """
        if seed is not None:
            self.seed = seed
            self.rng = np.random.default_rng(self.seed)
        else:
            self.rng = np.random.default_rng()

        self.num_people = int(self.rng.integers(2, 9)) # 2 to 8 people
        self.max_num_of_steps = self.num_people * 2  # cut + assign per person
        self.current_step = 0
        self.phase = ""  # initial phase
        self.cut_angles = []
        self.assigned_slices = []

        bbox, axes = self._sample_pizza()
        self.pizza_bbox = bbox
        self.pizza_axes = axes
        raw_peps = self._sample_pepperoni_layout(axes)
        cx, cy, _, _ = bbox
        a, b, rot = axes
        pepperonis = []

        def point_inside_pizza(x, y, pizza_cx, pizza_cy, a_e, b_e, rot_e, check_ratio=0.95):
            x_rel = x - pizza_cx
            y_rel = y - pizza_cy
            xr = x_rel * math.cos(-rot_e) - y_rel * math.sin(-rot_e)
            yr = x_rel * math.sin(-rot_e) + y_rel * math.cos(-rot_e)
            return (xr / (a_e*check_ratio))**2 + (yr / (b_e*check_ratio))**2 <= 1.0 + 1e-9

        for p in raw_peps:
            x_img = cx + (p['local_x']*math.cos(rot) - p['local_y']*math.sin(rot))
            y_img = cy + (p['local_x']*math.sin(rot) + p['local_y']*math.cos(rot))
            if point_inside_pizza(x_img, y_img, cx, cy, a, b, rot, check_ratio=0.95):
                h = 2.0 * p['b']
                w = 2.0 * p['a']
                prob = float(np.clip(0.5 + self.rng.uniform(0.2,1.0), 0.05, 1.0))
                pepperonis.append({'cx': x_img, 'cy': y_img, 'h': h, 'w': w, 'prob': prob, 'a': p['a'], 'b': p['b'], 'rot': p['rot']})

        if len(pepperonis) > self.max_pepperonis:
            pepperonis = list(self.rng.choice(pepperonis, self.max_pepperonis, replace=False))
        self.pepperonis = pepperonis

        obs = np.zeros((1 + self.max_pepperonis, 5), dtype=np.float32)
        obs[0,:] = [float(cx), float(cy), float(bbox[2]), float(bbox[3]), float(self.num_people)]
        for i, p in enumerate(self.pepperonis):
            if i >= self.max_pepperonis: break
            obs[1+i,:] = [p['cx'], p['cy'], p['h'], p['w'], p['prob']]
        self._make_pizza_raster()
        self.obs = obs
        return obs.copy(), self._get_info()

    def _make_pizza_raster(self):
        # -----------------------------
        # Precompute raster grids for fast reward (cache)
        # -----------------------------
        H = W = int(self.image_size)
        xs = np.arange(W) + 0.5   # pixel centers
        ys = np.arange(H) + 0.5
        self._X_grid, self._Y_grid = np.meshgrid(xs, ys)  # shape (H, W)

        # pizza geometry
        cx, cy, _, _ = self.pizza_bbox
        a_pizza, b_pizza, rot_pizza = self.pizza_axes

        # precompute rotated coordinates for pizza (and angles)
        dx = self._X_grid - cx
        dy = self._Y_grid - cy
        cosr = math.cos(-rot_pizza)
        sinr = math.sin(-rot_pizza)
        xr = dx * cosr - dy * sinr
        yr = dx * sinr + dy * cosr
        pizza_mask = ((xr / (a_pizza + 1e-12))**2 + (yr / (b_pizza + 1e-12))**2) <= 1.0
        self._pizza_mask = pizza_mask.astype(np.bool_)
        self._total_pizza_pixels = float(self._pizza_mask.sum())

        # precompute clockwise angle grid (0..360) once (angles at pixel centers)
        # math atan2 gives angle CCW from +x; convert to clockwise degrees to match our slice centers convention
        angles_ccw = (np.degrees(np.arctan2(self._Y_grid - cy, self._X_grid - cx)) + 360.0) % 360.0
        self._angles_cw = (360.0 - angles_ccw) % 360.0  # same convention used by slice centers

        # precompute pepperoni masks clipped to pizza
        self._pep_masks = []
        for pep in self.pepperonis:
            dxp = self._X_grid - pep['cx']
            dyp = self._Y_grid - pep['cy']
            cosrp = math.cos(-pep['rot'])
            sinrp = math.sin(-pep['rot'])
            xr_p = dxp * cosrp - dyp * sinrp
            yr_p = dxp * sinrp + dyp * cosrp
            mask = ((xr_p / (pep['a'] + 1e-12))**2 + (yr_p / (pep['b'] + 1e-12))**2) <= 1.0
            mask &= self._pizza_mask  # clip to pizza area
            self._pep_masks.append(mask.astype(np.bool_))

        # cache total pepperoni pixels as sum (optional)
        self._total_pepperoni_pixels = float(sum(mask.sum() for mask in self._pep_masks))

    def get_observation(self) -> np.ndarray:
        if self.obs is None:
            return self.reset()
        return self.obs.copy()

    def _scale_action_to_env(self, action):
        assert action.shape == (18,), "Action must have 18 elements"
        # --- Normalize raw_action to [0, 180] ---
        # Assuming raw_action in [-1,1], scale to [0,180]
        a = np.clip((action + 1.0) / 2.0 * 180.0, 0.0, 180.0)

        # --- Extract components ---
        angle = a[0]           # Cut angle
        assigned_slices = a[1:17] # 16 slice values
        phase_val = "cut" if a[17] < 90.0 else "assign"
        return angle, assigned_slices, phase_val


    def step(self, action):
        """Take a step and slice the pizza or assign slices."""
        angle, assigned_slices, phase_val = self._scale_action_to_env(action)  
        # Terminate if cut and assign phases are not alternated
        terminated = False
        truncated = False

        if (self.phase == phase_val) or (self.phase == "" and phase_val == "assign"):
            # Invalid phase transition
            terminated = True
            observation = self.get_observation()
            reward = 0.0
            info = self._get_info()
            return observation, reward, terminated, truncated, info

        # Process the action based on current phase
        if phase_val == "cut":
            # Perform cutting action - reward stays the same
            self.current_step += 1
            observation = self.get_observation()
            reward = self.current_reward  # Keep reward unchanged for cut phase
            
            # Transition to assign phase
            self.phase = "cut"
            self.cut_angles.append(angle)
            info = self._get_info()
            
        elif phase_val == "assign":
            # Perform assignment action - update reward
            self.current_step += 1
            self.assigned_slices.append(assigned_slices)
            new_reward, details = self.evaluate_cuts_and_assignment_raster_cached(
                cut_angles_deg=self.cut_angles,
                assignment=assigned_slices
            )
            
            # Update reward only on assign phase
            self.current_reward = new_reward
            reward = self.current_reward
            
            # Transition back to cut phase
            self.phase = "assign"
            
            observation = self.get_observation()
            
            # Check for episode completion
            if self.current_step >= self.max_num_of_steps:
                terminated = True
            
            info = self._get_info()
        
        return observation, reward, terminated, truncated, info
    
    # -----------------------------
    # Reward evaluation
    # -----------------------------
    def evaluate_cuts_and_assignment_raster_cached(self, cut_angles_deg, assignment,
                                                   weight_topping=0.6, weight_dough=0.4):
        """
        Fast evaluation using cached pizza and pepperoni masks computed at reset().
        - cut_angles_deg: sequence of k cut line angles (k between 1 and 8).
        - assignment: integer array length m (m = 2*k after processing), mapping slice index -> person index [0..num_people-1].
        Returns: (reward, details)
        """

        # --- build rays and slices ---
        rays = self._rays_from_cuts(cut_angles_deg)  # yields 2*k rays in [0,360)
        if rays.size < 2:
            return 0.0, {'reason': 'need at least one cut (-> 2 rays -> >=2 slices)'}
        # sort rays clockwise and build slices (centers,widths in clockwise degrees)
        rays_cw_sorted = self._cw_sorted_rays(rays)
        centers, widths = self._slices_from_sorted_rays(rays_cw_sorted)
        m = centers.size
        if m == 0:
            return 0.0, {'reason': 'no slices produced'}
        # --- validate assignment ---
        assignment = np.asarray(assignment, dtype=int)
        if assignment.size != m:
            return 0.0, {'reason': f'assignment length ({assignment.size}) != number of slices ({m})'}
        n = int(self.num_people)
        if np.any((assignment < 0) | (assignment >= n)):
            return 0.0, {'reason': 'assignment contains invalid person indices'}

        # --- compute slice masks (only) using cached angle grid ---
        # angles already in clockwise degrees in self._angles_cw
        slice_masks = []
        angles_cw = self._angles_cw  # shape (H, W)
        for c, w in zip(centers, widths):
            diff = np.abs(((angles_cw - c + 180.0) % 360.0) - 180.0)
            slice_masks.append(diff <= (w / 2.0 + 1e-9))

        # --- pizza area per slice (fast intersection with cached pizza mask) ---
        per_slice_pizza_area = np.zeros(m, dtype=float)
        for i, s_mask in enumerate(slice_masks):
            per_slice_pizza_area[i] = float((self._pizza_mask & s_mask).sum())

        # --- pepperoni area per slice (accumulate from cached pepperoni masks) ---
        per_slice_pepperoni_area = np.zeros(m, dtype=float)
        # total pepperoni pixels can also be obtained from self._total_pepperoni_pixels
        total_pep_pixels = 0.0
        for pep_mask in self._pep_masks:
            total_pep_pixels += float(pep_mask.sum())
            # accumulate per slice - inner loop over slices (m is small, <=16)
            for i, s_mask in enumerate(slice_masks):
                per_slice_pepperoni_area[i] += float((pep_mask & s_mask).sum())

        # --- assignment accumulation per person and constraint checks ---
        slices_per_person = np.zeros(n, dtype=int)
        pep_per_person = np.zeros(n, dtype=float)
        pizza_per_person = np.zeros(n, dtype=float)
        for i, p in enumerate(assignment):
            slices_per_person[p] += 1
            pep_per_person[p] += per_slice_pepperoni_area[i]
            pizza_per_person[p] += per_slice_pizza_area[i]

        # each person must have at least one slice, and at most two
        if np.any(slices_per_person == 0):
            return 0.0, {'reason': 'each person must have at least one slice', 'slices_per_person': slices_per_person.tolist()}
        if np.any(slices_per_person > 2):
            return 0.0, {'reason': 'no person may be assigned more than two slices', 'slices_per_person': slices_per_person.tolist()}

        # --- fairness scoring functions ---
        def fairness_score(arr):
            mean = float(arr.mean())
            if mean <= 1e-12:
                return 1.0 if np.allclose(arr, 0.0) else 0.0
            rel_dev = np.abs(arr - mean) / (mean + 1e-12)
            score = 1.0 - float(np.mean(rel_dev))
            return float(np.clip(score, 0.0, 1.0))

        topping_fairness = fairness_score(pep_per_person)
        dough_fairness = fairness_score(pizza_per_person)

        reward = float(np.clip(weight_topping * topping_fairness + weight_dough * dough_fairness, 0.0, 1.0))

        details = self._init_details()

        details['num_cuts'] = int(rays.size // 2)
        details['num_slices'] = int(m)
        details['centers_deg_cw'] = centers.tolist()
        details['widths_deg'] = widths.tolist()
        details['per_slice_pepperoni_pixels'] = per_slice_pepperoni_area.tolist()
        details['per_slice_pizza_pixels'] = per_slice_pizza_area.tolist()
        details['total_pepperoni_pixels'] = float(total_pep_pixels)
        details['total_pizza_pixels'] = float(self._total_pizza_pixels)
        details['assignment'] = assignment.tolist()
        details['slices_per_person'] = slices_per_person.tolist()
        details['pep_per_person'] = pep_per_person.tolist()
        details['pizza_per_person'] = pizza_per_person.tolist()
        details['topping_fairness'] = topping_fairness
        details['dough_fairness'] = dough_fairness
        details['reward'] = reward

        return reward, details

    def _init_details(self):

        details = {
            'num_cuts': int(0),
            'num_slices': int(0),
            'centers_deg_cw': list(),
            'widths_deg': list(),
            'per_slice_pepperoni_pixels': list(),
            'per_slice_pizza_pixels': list(),
            'total_pepperoni_pixels': float(0.0),
            'total_pizza_pixels': float(0.0),
            'assignment': list(),
            'slices_per_person': list(),
            'pep_per_person': list(),
            'pizza_per_person': list(),
            'topping_fairness': float(0.0),
            'dough_fairness': float(0.0),
            'reward': float(0.0)
        }
        return details
    
    def _check_details_valid(self, details):
        required_keys = [
            'num_cuts', 'num_slices', 'centers_deg_cw', 'widths_deg',
            'per_slice_pepperoni_pixels', 'per_slice_pizza_pixels',
            'total_pepperoni_pixels', 'total_pizza_pixels',
            'assignment', 'slices_per_person', 'pep_per_person',
            'pizza_per_person', 'topping_fairness', 'dough_fairness',
            'reward'
        ]
        for key in required_keys:
            if key not in details:
                return False, self._init_details()
        return True

    def _rays_from_cuts(self, cut_angles_deg):
        """Convert cut angles to rays (doubled)."""
        cut_angles = np.asarray(cut_angles_deg, dtype=float)
        rays = np.zeros(cut_angles.size * 2)
        for i, angle in enumerate(cut_angles):
            rays[2*i] = angle % 360.0
            rays[2*i+1] = (angle + 180.0) % 360.0
        return rays

    def _cw_sorted_rays(self, rays):
        """Sort rays in clockwise order (0 to 360)."""
        return np.sort(rays)

    def _slices_from_sorted_rays(self, rays_sorted):
        """Generate slice centers and widths from sorted rays."""
        if rays_sorted.size < 2:
            return np.array([]), np.array([])
        
        m = rays_sorted.size
        centers = np.zeros(m)
        widths = np.zeros(m)
        
        for i in range(m):
            r1 = rays_sorted[i]
            r2 = rays_sorted[(i + 1) % m]
            
            if r2 > r1:
                width = r2 - r1
                center = (r1 + r2) / 2.0
            else:
                width = (360.0 - r1) + r2
                center = (r1 + (r1 + width) / 2.0) % 360.0
            
            centers[i] = center % 360.0
            widths[i] = width
        
        return centers, widths

    def _compute_slice_areas(self, action):
        """Compute pepperoni area per slice (for rendering)."""
        action = np.asarray(action, dtype=float).flatten()
        m = action.size // 2
        if m == 0:
            return np.array([]), 0.0
        
        areas = np.zeros(m)
        for i, pep in enumerate(self.pepperonis):
            # Simple bounding box check for demo
            px, py = pep['cx'], pep['cy']
            angle = np.degrees(np.arctan2(py - self.pizza_bbox[1], 
                                         px - self.pizza_bbox[0])) % 360.0
            # Find which slice this pepperoni belongs to
            for j in range(m):
                slice_center = (action[j] % 360.0) if j < m else 0
                diff = np.abs(((angle - slice_center + 180.0) % 360.0) - 180.0)
                if diff <= 180.0 / m:
                    areas[j] += pep['a'] * pep['b'] * np.pi
        
        return areas, areas.sum()

    def _fairness_reward(self, areas):
        """Compute fairness reward from slice areas."""
        if len(areas) == 0 or areas.sum() < 1e-9:
            return 0.0
        mean = areas.mean()
        if mean < 1e-9:
            return 1.0 if np.allclose(areas, 0.0) else 0.0
        rel_dev = np.abs(areas - mean) / (mean + 1e-9)
        return float(np.clip(1.0 - np.mean(rel_dev), 0.0, 1.0))

    def evaluate_equal_angle_slices(self):
        """Evaluate reward for equal-angle slices."""
        n = self.num_people
        cut_angles = np.linspace(0, 360 - 360/n, n)
        assignment = np.arange(n)
        return self.evaluate_cuts_and_assignment_raster_cached(cut_angles, assignment)
    
    # -----------------------------
    # Rendering functions
    # -----------------------------

    def render_pizza_with_action(self,
                            cut_angles_deg,
                            assignment,
                            save_path=None,
                            alpha_slice=0.18,
                            figsize=(12, 10)):
        """
        Render pizza with cuts, slices, and person assignments.
        
        Args:
            cut_angles_deg: Array of cut angles in degrees
            assignment: Array mapping slice index to person index
            save_path: Path to save PNG (for GIF creation)
            alpha_slice: Transparency of slice overlay
            figsize: Figure size (width, height)
        """
        
        cut_angles_deg = np.asarray(cut_angles_deg, dtype=float)
        assignment = np.asarray(assignment, dtype=int)
        
        # Generate rays and slices
        rays = self._rays_from_cuts(cut_angles_deg)
        rays_sorted = self._cw_sorted_rays(rays)
        centers, widths = self._slices_from_sorted_rays(rays_sorted)
        
        m = centers.size  # number of slices
        n = int(self.num_people)
        
        cx, cy, _, _ = self.pizza_bbox
        a, b, rot = self.pizza_axes
        
        # Evaluate cuts and assignment to get reward and details
        reward, details = self.evaluate_cuts_and_assignment_raster_cached(
            cut_angles_deg=cut_angles_deg,
            assignment=assignment
        )
        
        # Create figure with subplots
        fig = plt.figure(figsize=figsize)
        
        # Main pizza view (left)
        ax_main = plt.subplot(1, 2, 1)
        ax_main.set_xlim(0, self.image_size)
        ax_main.set_ylim(0, self.image_size)
        ax_main.set_aspect('equal')
        ax_main.axis('off')
        
        # Person assignment views (right, stacked)
        axes_persons = []
        for person_idx in range(n):
            ax_person = plt.subplot(n, 2, 2 + person_idx * 2)
            ax_person.set_xlim(0, self.image_size)
            ax_person.set_ylim(0, self.image_size)
            ax_person.set_aspect('equal')
            ax_person.axis('off')
            axes_persons.append(ax_person)
        
        # Color map for slices
        cmap = plt.cm.get_cmap("tab20", m)
        
        # ---- Render main pizza view ----
        # Pizza crust
        crust = patches.Ellipse((cx, cy), 2*a*1.03, 2*b*1.03,
                                angle=np.rad2deg(rot), facecolor="#c68642", edgecolor="none")
        ax_main.add_patch(crust)
        
        # Pizza base
        base = patches.Ellipse((cx, cy), 2*a*0.97, 2*b*0.97,
                            angle=np.rad2deg(rot), facecolor="#f5d27f", edgecolor="none")
        ax_main.add_patch(base)
        
        # Slices on main view
        for i in range(m):
            wedge = patches.Wedge((cx, cy), a,
                                centers[i] - widths[i]/2,
                                centers[i] + widths[i]/2,
                                facecolor=cmap(i),
                                alpha=alpha_slice,
                                edgecolor='black',
                                linewidth=1.5)
            ax_main.add_patch(wedge)
        
        # Pepperonis on main view
        for p in self.pepperonis:
            ell = patches.Ellipse((p['cx'], p['cy']),
                                2*p['a'], 2*p['b'],
                                angle=np.rad2deg(p['rot']),
                                facecolor="#b11226",
                                edgecolor="darkred",
                                alpha=0.9,
                                linewidth=0.5)
            ax_main.add_patch(ell)
        
        ax_main.set_title(f"Pizza Cuts & Slices\nReward: {reward:.3f}", fontsize=11, fontweight='bold')
            
        # find reason in details and apply default values 
        det_valid, def_details = self._check_details_valid(details)
        if not det_valid:
            new_details = def_details
            new_details['reason'] = details['reason']
            details = new_details
        else:
            # ---- Render per-person views ----
            for person_idx in range(n):
                ax = axes_persons[person_idx]
                
                # Pizza crust & base
                crust = patches.Ellipse((cx, cy), 2*a*1.03, 2*b*1.03,
                                    angle=np.rad2deg(rot), facecolor="#c68642", edgecolor="none")
                ax.add_patch(crust)
                
                base = patches.Ellipse((cx, cy), 2*a*0.97, 2*b*0.97,
                                    angle=np.rad2deg(rot), facecolor="#f5d27f", edgecolor="none")
                ax.add_patch(base)
                
                # Highlight slices assigned to this person
                slices_for_person = np.where(assignment == person_idx)[0]
                
                for slice_idx in slices_for_person:
                    wedge = patches.Wedge((cx, cy), a,
                                        centers[slice_idx] - widths[slice_idx]/2,
                                        centers[slice_idx] + widths[slice_idx]/2,
                                        facecolor=cmap(slice_idx),
                                        alpha=alpha_slice + 0.2,
                                        edgecolor='black',
                                        linewidth=1.5)
                    ax.add_patch(wedge)
                
                # Pepperonis on person view
                for p in self.pepperonis:
                    ell = patches.Ellipse((p['cx'], p['cy']),
                                        2*p['a'], 2*p['b'],
                                        angle=np.rad2deg(p['rot']),
                                        facecolor="#b11226",
                                        edgecolor="darkred",
                                        alpha=0.9,
                                        linewidth=0.5)
                    ax.add_patch(ell)
                #ToDo: Make this more stable to react on no rewards calculated

                # Info for this person
                pep_area = details['pep_per_person'][person_idx]
                pizza_area = details['pizza_per_person'][person_idx]
                slices_count = details['slices_per_person'][person_idx]
                
                info_text = (f"Person {person_idx}\n"
                            f"Slices: {slices_count}\n"
                            f"Pepperoni: {pep_area:.1f}px²\n"
                            f"Pizza: {pizza_area:.1f}px²")
                
                ax.text(10, self.image_size - 20,
                    info_text,
                    fontsize=9,
                    bbox=dict(facecolor=cmap(slices_for_person[0] if len(slices_for_person) > 0 else 0), 
                                alpha=0.3),
                    verticalalignment='top')
                
                ax.set_title(f"Person {person_idx}", fontsize=10, fontweight='bold')
        
        # Overall info panel
        fig.text(0.5, 0.02, 
                f"Total Pepperoni: {details['total_pepperoni_pixels']:.1f}px² | "
                f"Total Pizza: {details['total_pizza_pixels']:.1f}px² | "
                f"Topping Fairness: {details['topping_fairness']:.3f} | "
                f"Dough Fairness: {details['dough_fairness']:.3f}"
                f"reason: {details['reason']}" if details['reason'] else "",
                ha='center', fontsize=10, 
                bbox=dict(facecolor='white', alpha=0.8))
        
        plt.tight_layout(rect=[0, 0.04, 1, 1])
        
        if save_path:
            plt.savefig(save_path, bbox_inches="tight", dpi=150, format='png')
            print(f"Saved render → {save_path}")
        
        plt.close(fig)
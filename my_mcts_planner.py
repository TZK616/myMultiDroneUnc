# my_mcts_planner.py
import time, math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np
from multi_drone import MultiDroneUnc


def make_action_vectors(change_altitude: bool) -> np.ndarray:
    if change_altitude:
        return np.array([[dx, dy, dz]
                        for dx in (-1, 0, 1)
                        for dy in (-1, 0, 1)
                        for dz in (-1, 0, 1)
                        if not (dx == 0 and dy == 0 and dz == 0)], dtype=np.int32)  # 26
    else:
        return np.array([[dx, dy, 0]
                        for dx in (-1, 0, 1)
                        for dy in (-1, 0, 1)
                        if not (dx == 0 and dy == 0)], dtype=np.int32)              # 8

def encode_joint_action(per_drone_idxs: np.ndarray, per_drone_action_count: int) -> int:
    base = 1
    out = 0
    for a in per_drone_idxs:
        out += int(a) * base
        base *= per_drone_action_count
    return out

# ---------- MCTS node ----------
@dataclass
class Node:
    state_key: Tuple = None
    N: int = 0
    children: Dict[int, "Node"] = field(default_factory=dict)  # action -> child
    Nsa: Dict[int, int] = field(default_factory=dict)
    Q: Dict[int, float] = field(default_factory=dict)
    shortlist: List[int] = None  # joint actions (encoded ints)

class MyMCTSPlanner:
    def __init__(self, env: MultiDroneUnc,
                 K_per_drone: int = 3,
                 c_uct: float = 1.0,
                 C_pw: float = 1.0, alpha_pw: float = 0.5,
                 rollout_eps: float = 0.1,
                 rollout_hmax: int = 20):
        self.env = env
        self.cfg = env.get_config()
        self.K = K_per_drone
        self.c = c_uct
        self.C_pw, self.alpha_pw = C_pw, alpha_pw
        self.eps = rollout_eps
        self.Hmax = rollout_hmax
        self.gamma = self.cfg.discount_factor

        # Precompute statics
        self.act_vecs = make_action_vectors(self.cfg.change_altitude)  # (A,3)
        self.A = int(self.act_vecs.shape[0])                           # 26 or 8
        self.Nd = int(len(self.cfg.start_positions))                   # #drones
        self.gridX, self.gridY, self.gridZ = map(int, self.cfg.grid_size)
        self.goal_arr = np.array(self.cfg.goal_positions, dtype=np.int32)  # (N,3)
        self.obstacles = set(map(tuple, self.cfg.obstacle_cells or []))

        # MCTS storage
        self.table: Dict[Tuple, Node] = {}

    # ---------- public API ----------
    def plan(self, current_state: np.ndarray, planning_time_per_step: float) -> int:
        root = self._get_node(current_state)
        t_end = time.time() + max(0.01, float(planning_time_per_step))

        while time.time() < t_end:
            path: List[Tuple[Node, int]] = []
            s = current_state.copy()
            node = root
            done = self._is_terminal(s)

            # ----- SELECTION with progressive widening -----
            while not done and len(node.children) > 0:
                if len(node.children) < self.C_pw * (1 + node.N) ** self.alpha_pw:
                    break
                a = self._select_action(node)
                path.append((node, a))
                s, r, done, _ = self.env.simulate(s, a)
                node = self._get_node(s)

            # ----- EXPANSION -----
            if not done:
                if node.shortlist is None:
                    node.shortlist = self._build_shortlist(s)  # list[int]
                a_new = self._pick_unexpanded(node.shortlist, node.children)
                if a_new is not None:
                    path.append((node, a_new))
                    s, r, done, _ = self.env.simulate(s, a_new)
                    child = self._get_node(s)
                    node.children[a_new] = child
                    node = child

            # ----- ROLLOUT -----
            G = 0.0; depth = 0
            while not done and depth < self.Hmax:
                a_roll = self._rollout_policy(s)
                s, r, done, _ = self.env.simulate(s, a_roll)
                G += (self.gamma ** depth) * float(r)
                depth += 1

            # ----- BACKPROP -----
            while path:
                nd, a = path.pop()
                nd.N = nd.N + 1
                nd.Nsa[a] = nd.Nsa.get(a, 0) + 1
                q_old = nd.Q.get(a, 0.0)
                nd.Q[a] = q_old + (G - q_old) / nd.Nsa[a]

        # choose action at root: max visits (robust) or max Q
        if len(root.children) == 0:
            # If nothing expanded (tiny budget), fall back to greedy one-shot
            greedy = self._greedy_joint_action(current_state)
            return greedy
        return max(root.children.keys(), key=lambda a: root.Nsa.get(a, 0))

    # ---------- selection ----------
    def _select_action(self, node: Node) -> int:
        lnN = math.log(max(1, node.N))
        best_a, best_score = None, -1e18
        for a in node.children.keys():
            nsa = node.Nsa.get(a, 0)
            q = node.Q.get(a, 0.0)
            u = self.c * math.sqrt(lnN / (nsa + 1e-9))
            score = q + u
            if score > best_score:
                best_score, best_a = score, a
        return best_a

    # ---------- shortlist construction (K=3 + prefilter + reached=no-decision) ----------
    def _build_shortlist(self, s: np.ndarray) -> List[int]:
        per_drone_lists: List[List[int]] = []
        for i in range(self.Nd):
            pos = s[i, :3]
            reached = bool(s[i, 3])
            if reached:
                # already at goal: only keep a "hold" intent (see note below)
                per_drone_lists.append([self._hold_intent_index(pos)])
            else:
                dirs = self._dirs_towards_goal_ranked(pos, self.goal_arr[i])
                topk = dirs[:self.K] if len(dirs) >= self.K else dirs
                per_drone_lists.append(topk if topk else [self._hold_intent_index(pos)])

        # Cartesian + intent prefilter (bounds/obstacle/same-cell)
        out: List[int] = []
        intent_positions = s[:, :3].copy()

        def dfs(idx, cur_idxs, cur_pos):
            if idx == self.Nd:
                out.append(encode_joint_action(np.array(cur_idxs, dtype=np.int32), self.A))
                return
            for a_idx in per_drone_lists[idx]:
                nxt = cur_pos[idx] + self.act_vecs[a_idx]
                # bounds
                if not (0 <= nxt[0] < self.gridX and
                        0 <= nxt[1] < self.gridY and
                        0 <= nxt[2] < self.gridZ):
                    continue
                # obstacle
                if tuple(nxt.tolist()) in self.obstacles:
                    continue
                # same-cell intent
                conflict = False
                for j in range(idx):
                    if (nxt == cur_pos[j]).all():
                        conflict = True; break
                if conflict:
                    continue
                saved = cur_pos[idx].copy()
                cur_pos[idx] = nxt
                cur_idxs.append(a_idx)
                dfs(idx + 1, cur_idxs, cur_pos)
                cur_idxs.pop()
                cur_pos[idx] = saved

        dfs(0, [], intent_positions.copy())

        # Fallback: if everything filtered out, at least return a greedy action
        if not out:
            out = [self._greedy_joint_action(s)]
        return out

    # ----- rollout policy: per-drone ε-greedy towards goal with greedy conflict fix -----
    def _rollout_policy(self, s: np.ndarray) -> int:
        per_idxs: List[int] = []
        intent_positions = s[:, :3].copy()
        for i in range(self.Nd):
            if bool(s[i, 3]):  # reached
                per_idxs.append(self._hold_intent_index(intent_positions[i]))
                continue
            ranked = self._dirs_towards_goal_ranked(intent_positions[i], self.goal_arr[i])
            k = min(self.K, len(ranked)) if len(ranked) > 0 else 0
            chosen = None
            if k > 0:
                # epsilon-greedy among top-k
                if np.random.rand() < self.eps:
                    chosen = ranked[np.random.randint(k)]
                else:
                    chosen = ranked[0]
                # greedy conflict fix by falling back
                try_idx = 0
                while try_idx < k:
                    cand = ranked[try_idx]
                    nxt = intent_positions[i] + self.act_vecs[cand]
                    if self._in_bounds(nxt) and tuple(nxt.tolist()) not in self.obstacles \
                       and not any((nxt == intent_positions[j]).all() for j in range(i)):
                        per_idxs.append(cand); intent_positions[i] = nxt; break
                    try_idx += 1
                if try_idx == k:
                    per_idxs.append(self._hold_intent_index(intent_positions[i]))
            else:
                per_idxs.append(self._hold_intent_index(intent_positions[i]))
        return encode_joint_action(np.array(per_idxs, dtype=np.int32), self.A)

    # ---------- small utilities ----------
    def _get_node(self, s: np.ndarray) -> Node:
        key = tuple(map(int, s.reshape(-1)))
        if key not in self.table:
            self.table[key] = Node(state_key=key)
        return self.table[key]

    def _is_terminal(self, s: np.ndarray) -> bool:
        # success iff all reached (1); crash termination handled inside env.simulate/step
        return bool(np.all(s[:, 3] == 1))

    def _in_bounds(self, p: np.ndarray) -> bool:
        return (0 <= p[0] < self.gridX) and (0 <= p[1] < self.gridY) and (0 <= p[2] < self.gridZ)

    def _hold_intent_index(self, pos: np.ndarray) -> int:
        """
        Pick a fixed index to represent a "do-nothing intent" for reached drones.
        Note: The environment itself decides stochastic "stay"; this only affects shortlist/rollout intent.
        Choosing 0 is fine as long as conflict checks handle it.
        """
        return 0

    def _dirs_towards_goal_ranked(self, pos: np.ndarray, goal: np.ndarray) -> List[int]:
        """
        Rank action indices by heuristic reduction in L1 distance to goal.
        Penalise out-of-bounds/obstacles heavily. Break ties by preferring axis-aligned moves.
        """
        cur_d = int(np.abs(goal - pos).sum())
        scored: List[Tuple[Tuple[float, float], int]] = []
        for idx, dv in enumerate(self.act_vecs):
            nxt = pos + dv
            if not self._in_bounds(nxt) or tuple(nxt.tolist()) in self.obstacles:
                gain = -1e6
            else:
                gain = cur_d - int(np.abs(goal - nxt).sum())
            # Prefer axis moves (1 nonzero) over diagonals (2/3 nonzero) when gains tie
            tie = -np.count_nonzero(dv)
            scored.append(((-gain, -tie), idx))  # negative for ascending sort
        scored.sort()
        return [idx for _, idx in scored]

    def _pick_unexpanded(self, shortlist: List[int], children: Dict[int, Node]):
        for a in shortlist:
            if a not in children:
                return a
        return None

    def _greedy_joint_action(self, s: np.ndarray) -> int:
        per: List[int] = []
        for i in range(self.Nd):
            if bool(s[i, 3]):
                per.append(self._hold_intent_index(s[i, :3]))
            else:
                ranked = self._dirs_towards_goal_ranked(s[i, :3], self.goal_arr[i])
                per.append(ranked[0] if ranked else self._hold_intent_index(s[i, :3]))
        return encode_joint_action(np.array(per, dtype=np.int32), self.A)

    # Optional: helper to turn state_key back to array (used only if needed)
    def state_key_to_array(self, key: Tuple[int]) -> np.ndarray:
        arr = np.array(key, dtype=np.int32).reshape(self.Nd, 4)
        return arr
"""ConnectX agent driven by the Rust ``connectx_engine`` MCTS.

Public entry point (Kaggle ConnectX signature)::

	def act(observation, configuration) -> int

``agent`` is an alias for ``act`` so the file can be submitted directly.

Strategy
--------
The board only ever advances through the Rust engine via ``step(col)`` from an
empty board, so we first *reconstruct* the current position by replaying moves
(mark 1 on even plies, mark 2 on odd plies). We then run PUCT MCTS in the engine.

Leaf evaluation uses the trained **AlphaZero policy/value network** (``best.pt``)
when torch and the checkpoint are available: the net supplies the search priors
and the leaf value. If torch or the checkpoint is missing we fall back to uniform
priors with a **random-rollout** leaf value, which is correct for any ``rows`` /
``columns`` / ``inarow``.

Robustness: immediate wins and blocks are always checked cheaply first, and if
the engine wheel is missing or a position cannot be reconstructed we fall back
to a lightweight tactical policy so the game still runs.
"""

from __future__ import annotations

import hashlib
import os
import random
import sys
import time

# Make sibling modules (tool.py) and the bundled engine/checkpoint importable no
# matter what the host sets as the working directory -- Kaggle extracts the
# submission tarball to a temp dir and runs main.py from there.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import tool

try:
	from connectx_engine import ConnectX, Mcts

	_ENGINE_OK = True
except Exception:  # pragma: no cover - engine wheel not built/installed
	ConnectX = None
	Mcts = None
	_ENGINE_OK = False

# --- Trained AlphaZero policy/value network (optional) --------------------
# Drives the search when torch and a checkpoint are present; otherwise the
# search falls back to uniform priors + random rollouts (see ``_mcts_move``).
try:
	import torch
	import torch.nn as nn

	_TORCH_OK = True
except Exception:  # pragma: no cover - torch not available in the runtime
	torch = None
	nn = None
	_TORCH_OK = False

# Checkpoint location. Defaults to ``best.pt`` next to this file (as packed into
# the Kaggle tarball); override with the CONNECTX_MODEL env var.
cwd = '/kaggle_simulations/agent/'
if os.path.exists(cwd):
	sys.path.append(cwd)
else:
	cwd = '/home/charles/Documents/connectx/python/checkpoints/'
MODEL_FILE = cwd + "best.pt"


if _TORCH_OK:

	class PolicyValueNet(nn.Module):
		"""Conv stem + Transformer encoder with policy and value heads.

		Self-contained copy of ``connectx.model.PolicyValueNet`` with the
		architecture hardcoded to match ``best.pt`` (conv 3->64->128->128,
		d_model 128, 4 heads, 15 encoder layers, positional grid 10x10, policy
		head over 10 columns). The fully-convolutional stem supports any
		H x W <= (max_rows, max_cols); the positional embedding and policy
		logits are sliced to the actual board.
		"""

		def __init__(self, conv=(64, 128), d_model=128, n_heads=4, n_layers=15,
					 max_rows=10, max_cols=10):
			super().__init__()
			c1, c2 = conv
			self.stem = nn.Sequential(
				nn.Conv2d(3, c1, 3, padding=1), nn.BatchNorm2d(c1), nn.ReLU(inplace=True),
				nn.Conv2d(c1, c2, 3, padding=1), nn.BatchNorm2d(c2), nn.ReLU(inplace=True),
				nn.Conv2d(c2, d_model, 3, padding=1), nn.BatchNorm2d(d_model), nn.ReLU(inplace=True),
			)
			self.pos_embed = nn.Parameter(torch.zeros(1, d_model, max_rows, max_cols))
			layer = nn.TransformerEncoderLayer(
				d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
				activation="gelu", batch_first=True, norm_first=True,
			)
			self.encoder = nn.TransformerEncoder(
				layer, num_layers=n_layers, enable_nested_tensor=False
			)
			self.policy_head = nn.Sequential(
				nn.Linear(d_model, 256), nn.ReLU(inplace=True), nn.Linear(256, max_cols)
			)
			self.value_head = nn.Sequential(
				nn.Linear(d_model, 256), nn.ReLU(inplace=True), nn.Linear(256, 1)
			)

		def forward(self, x):
			# x: [B, 3, H, W]  (row 0 = bottom, engine-oriented)
			_, _, h, w = x.shape
			feat = self.stem(x) + self.pos_embed[:, :, :h, :w]
			tokens = feat.flatten(2).transpose(1, 2)          # [B, H*W, d]
			pooled = self.encoder(tokens).mean(dim=1)          # [B, d]
			policy_logits = self.policy_head(pooled)[:, :w]    # [B, W]
			value = torch.tanh(self.value_head(pooled)).squeeze(-1)  # [B]
			return policy_logits, value


def _load_model():
	"""Load the trained net once at import. Returns an eval-mode model, or
	``None`` if torch or the checkpoint is missing / mismatched (the search then
	falls back to uniform priors + random rollouts)."""
	if not _TORCH_OK:
		print('torch is not ok')
		return None
	path = MODEL_FILE
	print(f'path = {path}')
	if not os.path.isabs(path):
		path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
	if not os.path.exists(path):
		print('net path do not exist')
		return None
	try:
		net = PolicyValueNet()
		ckpt = torch.load(path, map_location="cpu", weights_only=False)
		state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
		net.load_state_dict(state)
		net.eval()
		torch.set_grad_enabled(False)
		print('net has load properly')
		return net
	except Exception as e:  # pragma: no cover - corrupt / architecture mismatch
		print('net did not load properly')
		import traceback
		traceback.print_exception(e)
		return None


_MODEL = _load_model()


def _warmup_model(model):
	"""Trigger torch's lazy init (thread pool, first-forward kernel setup) once at
	import so the first real move isn't penalised by cold-start latency, which
	would otherwise blow the per-move deadline on move 1."""
	if model is None:
		return
	try:
		with torch.inference_mode():
			model(torch.zeros(1, 3, 6, 7))
	except Exception:  # pragma: no cover - warmup is best-effort
		pass


_warmup_model(_MODEL)

# Search budget. In rollout mode the playout is done in Python, so keep the
# count modest; in neural mode each simulation is one (CPU) net forward pass, so
# the fixed-count used in deterministic play is smaller. During stochastic play
# ``TIME_BUDGET`` is the real cap in both modes.
SIMULATIONS = 2000     # rollout-mode simulation cap (upper bound; deadline governs)
NN_SIMULATIONS = 2000  # neural-mode simulation cap (upper bound; deadline governs)
# Wall-clock budget for the *whole* act() call. Kept well under Kaggle's ~2s
# per-step limit to leave margin for the predictive cutoff's last simulation and
# any host-side overhead.
TIME_BUDGET = 1.9  # seconds of wall-clock per move
C_PUCT = 2.0

# Deterministic mode. When ``SEED`` is not None the agent is fully reproducible:
# each position derives its own RNG stream from ``SEED`` (independent of call
# history), and the search runs a *fixed* ``SIMULATIONS`` count -- the wall-clock
# cutoff is ignored so a faster/slower machine can't change the result.
# Defaults from the CONNECTX_SEED env var (unset/empty -> stochastic play).
def _seed_from_env():
	raw = os.environ.get("CONNECTX_SEED", "").strip()
	if raw == "":
		return None
	try:
		return int(raw)
	except ValueError:
		return abs(hash(raw))


SEED = _seed_from_env()


def set_seed(seed):
	"""Enable deterministic play. ``seed`` may be any int (or None to disable)."""
	global SEED
	SEED = seed


def clear_seed():
	"""Disable deterministic play (return to stochastic search)."""
	global SEED
	SEED = None


def _derive_seed(base, board, mark) -> int:
	"""A stable 64-bit seed for one position -- same board+mark+base always maps
	to the same stream, regardless of PYTHONHASHSEED or prior calls."""
	h = hashlib.sha256()
	h.update(str(base).encode())
	h.update(bytes([mark & 0xFF]))
	h.update(bytes(v & 0xFF for v in board))
	return int.from_bytes(h.digest()[:8], "big")

# Engine constraints (see rust/src/game.rs).
_ROWS_RANGE = (6, 10)
_COLS_RANGE = (6, 10)
_CONNECT_RANGE = (3, 5)


def _dims_ok(rows: int, columns: int, inarow: int) -> bool:
	return (
		_ROWS_RANGE[0] <= rows <= _ROWS_RANGE[1]
		and _COLS_RANGE[0] <= columns <= _COLS_RANGE[1]
		and _CONNECT_RANGE[0] <= inarow <= _CONNECT_RANGE[1]
		and inarow <= min(rows, columns)
	)


def _forced_move(board, mark, rows, columns, inarow, legal):
	"""Return an immediate winning move, else a move blocking the opponent's
	immediate win, else ``None``."""
	opp = 2 if mark == 1 else 1
	for c in legal:  # take a win
		b = list(board)
		tool.drop_piece(b, c, mark, rows, columns)
		if tool.check_win(b, mark, rows, columns, inarow):
			return c
	for c in legal:  # block a loss
		b = list(board)
		tool.drop_piece(b, c, opp, rows, columns)
		if tool.check_win(b, opp, rows, columns, inarow):
			return c
	return None


def _tactical_move(board, mark, rows, columns, inarow, legal):
	"""Cheap fallback: win, block, else the most central legal column."""
	forced = _forced_move(board, mark, rows, columns, inarow, legal)
	if forced is not None:
		return forced
	center = columns // 2
	return min(legal, key=lambda c: abs(c - center))


def _replay_order(stacks, columns, total):
	"""Find a legal drop order reproducing ``stacks`` (per-column, bottom->top)
	under strict alternation (mark 1 on even plies). Returns the column order or
	``None``. Uses DFS with dead-state memoisation -- a plain left-to-right greedy
	can strand a colour behind an unplaced piece, so backtracking is required."""
	lens = [len(s) for s in stacks]
	dead = set()
	order = []

	def dfs(ptr, ply):
		if ply == total:
			return True
		if ptr in dead:
			return False
		needed = 1 if ply % 2 == 0 else 2  # mark 1 moves first
		for c in range(columns):
			if ptr[c] < lens[c] and stacks[c][ptr[c]] == needed:
				order.append(c)
				nxt = ptr[:c] + (ptr[c] + 1,) + ptr[c + 1:]
				if dfs(nxt, ply + 1):
					return True
				order.pop()
		dead.add(ptr)
		return False

	if dfs(tuple([0] * columns), 0):
		return order
	return None


def _reconstruct(board, rows, columns, inarow):
	"""Rebuild the engine state by replaying moves. Returns a ``ConnectX`` or
	``None`` if the position cannot be reconstructed (should not happen for a
	legally reached board)."""
	# Per-column stacks, bottom -> top.
	stacks = []
	for c in range(columns):
		stack = []
		for r in range(rows - 1, -1, -1):  # bottom row is rows-1
			v = board[r * columns + c]
			if v == 0:
				break
			stack.append(v)
		stacks.append(stack)

	total = sum(len(s) for s in stacks)
	order = _replay_order(stacks, columns, total)
	if order is None:
		return None

	game = ConnectX(rows, columns, inarow)
	for c in order:
		game.step(c)
	return game


def _rollout_value(tensor, rows, columns, inarow, rng) -> float:
	"""Random playout from the leaf described by ``tensor``.

	``rng`` is the random source (the global ``random`` module, or a seeded
	``random.Random`` in deterministic mode).

	Returns the outcome from the perspective of the leaf's player-to-move:
	``+1`` win, ``-1`` loss, ``0`` draw. The tensor has three ``rows*columns``
	planes: channel 0 = to-move pieces, channel 1 = opponent, channel 2 = turn
	indicator. Rows are engine-oriented (row 0 = bottom).
	"""
	plane = rows * columns
	# grid[(r, c)] -> 1 (to-move side) or 2 (opponent side); heights per column.
	grid = {}
	heights = [0] * columns
	for r in range(rows):
		for c in range(columns):
			idx = r * columns + c
			if tensor[idx] == 1.0:
				grid[(r, c)] = 1
				heights[c] += 1
			elif tensor[plane + idx] == 1.0:
				grid[(r, c)] = 2
				heights[c] += 1

	side = 1  # leaf's player-to-move plays first in the rollout
	while True:
		legal = [c for c in range(columns) if heights[c] < rows]
		if not legal:
			return 0.0  # drawn playout
		c = rng.choice(legal)
		r = heights[c]
		grid[(r, c)] = side
		heights[c] += 1
		if _rollout_wins(grid, side, r, c, rows, columns, inarow):
			return 1.0 if side == 1 else -1.0
		side = 2 if side == 1 else 1


def _rollout_wins(grid, side, r, c, rows, columns, inarow) -> bool:
	"""True if the piece just placed at ``(r, c)`` completes an ``inarow`` line."""
	for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
		count = 1
		for sign in (1, -1):
			rr, cc = r + dr * sign, c + dc * sign
			while (
				0 <= rr < rows
				and 0 <= cc < columns
				and grid.get((rr, cc)) == side
			):
				count += 1
				rr += dr * sign
				cc += dc * sign
		if count >= inarow:
			return True
	return False


def _nn_eval(model, tensor, rows, columns):
	"""Evaluate one leaf with the net. ``tensor`` is the flat ``3*rows*columns``
	leaf encoding from the engine (channel 0 = to-move, 1 = opponent, 2 = turn
	indicator; row 0 = bottom). Returns ``(policy[columns], value)`` from the
	leaf player-to-move's perspective -- exactly what ``expand_and_backprop``
	consumes, matching the training-time contract in ``connectx.self_play``."""
	x = np.ascontiguousarray(tensor, dtype=np.float32).reshape(1, 3, rows, columns)
	with torch.inference_mode():
		logits, value = model(torch.from_numpy(x))
		policy = torch.softmax(logits, dim=1)[0].numpy()
	return np.ascontiguousarray(policy, dtype=np.float32), float(value.reshape(-1)[0])


def _mcts_move(game, rows, columns, inarow, sims, deadline, rng, model, mcts_seed):
	"""Run engine MCTS from ``game`` and return the most-visited legal column.

	When ``model`` is not ``None`` the net supplies each leaf's priors and value;
	otherwise the search uses uniform priors with a random-rollout value.

	``deadline`` is an absolute ``time.time()`` value (``None`` = no time limit).
	The loop stops *before* starting a simulation it estimates it cannot finish in
	time -- a predictive cutoff, so we never overshoot by a whole simulation the
	way a "check-then-run" test does. ``sims`` is a hard upper bound. At least one
	simulation always runs so the visit counts are meaningful.
	"""
	mcts = Mcts(
		game,
		c_puct=C_PUCT,
		dirichlet_epsilon=0.0,  # no root noise during real play
		seed=mcts_seed,
	)
	uniform = np.full(columns, 1.0 / columns, dtype=np.float32)

	start = time.time()
	done = 0
	while done < sims:
		# Predictive cutoff: after the first sim we know the mean cost of one
		# simulation; stop if starting another would likely cross the deadline.
		# The 1.3x margin absorbs per-sim jitter. done == 0 always runs once.
		if deadline is not None and done > 0:
			now = time.time()
			mean_sim = (now - start) / done
			if now + 1.3 * mean_sim >= deadline:
				break
		leaf = mcts.select()
		if leaf is not None:
			if model is not None:
				policy, value = _nn_eval(model, leaf, rows, columns)
			else:
				policy = uniform
				value = _rollout_value(leaf, rows, columns, inarow, rng)
			mcts.expand_and_backprop(policy, value)
		done += 1

	visits = mcts.visit_counts()
	legal = game.legal_moves()
	if not legal:
		return None
	return max(legal, key=lambda c: visits[c])


def act(observation, configuration) -> int:
	"""Choose a column to drop into for the current position."""
	# Start the clock first: the deadline covers *all* of act() -- reconstruction,
	# the forced-move scan, the search, and final selection -- not just the MCTS
	# loop, so total wall-clock stays under Kaggle's per-step limit.
	t0 = time.time()
	columns = int(configuration.columns)
	rows = int(configuration.rows)
	inarow = int(configuration.inarow)
	board = list(observation.board)
	mark = int(observation.mark)

	legal = tool.legal_moves(board, columns)
	if not legal:
		return 0
	# print(MODEL_FILE)
	# Always grab a forced win / block first: cheap and never wrong.
	forced = _forced_move(board, mark, rows, columns, inarow, legal)
	if forced is not None:
		return forced

	if _ENGINE_OK and _dims_ok(rows, columns, inarow):
		game = _reconstruct(board, rows, columns, inarow)
		if game is not None:
			if SEED is not None:
				# Deterministic: per-position RNG + seed. The wall-clock deadline
				# is still enforced as a *hard safety cap* so we can never blow the
				# Kaggle timeout; keep the sim count modest and it won't trigger,
				# preserving reproducibility on comparable hardware.
				move_seed = _derive_seed(SEED, board, mark)
				rng = random.Random(move_seed)
			else:
				move_seed = random.randrange(1 << 63)
				rng = random
			deadline = t0 + TIME_BUDGET
			sims = NN_SIMULATIONS if _MODEL is not None else SIMULATIONS
			move = _mcts_move(
				game, rows, columns, inarow, sims, deadline, rng, _MODEL, move_seed
			)
			if move is not None and move in legal:
				return move

	return _tactical_move(board, mark, rows, columns, inarow, legal)


# Kaggle loads the callable by name; expose both spellings.
agent = act

"""ConnectX agent driven by the Rust ``connectx_engine`` MCTS + AlphaZero net.

Public entry point (Kaggle ConnectX signature)::

	def act(observation, configuration) -> int

``agent`` is an alias for ``act`` so the file can be submitted directly.

Strategy
--------
The board only ever advances through the Rust engine via ``step(col)`` from an
empty board, so we first *reconstruct* the current position by replaying moves
(mark 1 on even plies, mark 2 on odd plies). We then run PUCT MCTS in the engine
with the trained **AlphaZero policy/value network** (``best.pt``) supplying the
priors and the leaf value.

NO FALLBACKS. Every dependency -- the ``connectx_engine`` wheel, ``torch``, and
the ``best.pt`` checkpoint -- is a hard requirement. If any is missing or broken
the agent prints the full error and raises, rather than silently degrading to
weaker play (which is impossible to diagnose from the outside). The only cheap
shortcut kept is the immediate win / block check, which is always correct.
"""

from __future__ import annotations

import hashlib
import os
import random
import sys
import time
import traceback

# Locate the directory this agent was unpacked into so its bundled files
# (tool.py, connectx_engine/, best.pt) resolve regardless of the host's working
# directory. Kaggle exec's the agent source WITHOUT a __file__ and mounts it at
# /kaggle_simulations/agent/, so try that first, then fall back to this file's
# own location (normal import) or the current directory.
if os.path.isdir("/kaggle_simulations/agent"):
	AGENT_DIR = "/kaggle_simulations/agent"
else:
	# print(os.getcwd())
	AGENT_DIR = os.getcwd() + '/python/checkpoints/'
if AGENT_DIR not in sys.path:
	sys.path.insert(0, AGENT_DIR)

import numpy as np

import tool

# --- Hard dependency: the Rust engine -------------------------------------
try:
	from connectx_engine import ConnectX, Mcts
except Exception:
	print("[connectx] FATAL: could not import connectx_engine", flush=True)
	traceback.print_exc()
	raise

# --- Hard dependency: torch -----------------------------------------------
try:
	import torch
	import torch.nn as nn
except Exception:
	print("[connectx] FATAL: could not import torch", flush=True)
	traceback.print_exc()
	raise

# Checkpoint location. On Kaggle it is AGENT_DIR/best.pt (the submission root);
# locally we also probe the cwd and walk up looking for checkpoints/best.pt so
# the notebook test works from any working directory. This is only about *finding*
# the file -- it is still a hard requirement: if none of these exist, _load_model
# raises. Override explicitly with the CONNECTX_MODEL env var.
def _resolve_model():
	cand = os.environ.get("CONNECTX_MODEL", "").strip()
	if cand and os.path.exists(cand):
		return cand
	for p in (os.path.join(AGENT_DIR, "best.pt"), os.path.join(os.getcwd(), "best.pt")):
		if os.path.exists(p):
			return p
	d = os.getcwd()  # walk up: find <repo>/python/checkpoints/best.pt from anywhere
	while True:
		p = os.path.join(d, "checkpoints", "best.pt")
		if os.path.exists(p):
			return p
		nd = os.path.dirname(d)
		if nd == d:
			break
		d = nd
	return os.path.join(AGENT_DIR, "best.pt")  # canonical path for the error message


MODEL_FILE = _resolve_model()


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
	"""Load the trained net once at import. Raises (loudly) on any failure -- a
	missing/corrupt/mismatched checkpoint must surface, not be swallowed."""
	print(f"[connectx] loading checkpoint: {MODEL_FILE}", flush=True)
	if not os.path.exists(MODEL_FILE):
		raise FileNotFoundError(f"checkpoint not found: {MODEL_FILE}")
	net = PolicyValueNet()
	ckpt = torch.load(MODEL_FILE, map_location="cpu", weights_only=False)
	state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
	net.load_state_dict(state)
	net.eval()
	torch.set_grad_enabled(False)
	print("[connectx] checkpoint loaded OK", flush=True)
	return net


try:
	_MODEL = _load_model()
except Exception:
	print("[connectx] FATAL: model load failed", flush=True)
	traceback.print_exc()
	raise


def _warmup_model(model):
	"""Trigger torch's lazy init (thread pool, first-forward kernel setup) once at
	import so the first real move isn't penalised by cold-start latency. A failure
	here means real moves would fail too, so let it surface."""
	try:
		with torch.inference_mode():
			model(torch.zeros(1, 3, 6, 7))
	except Exception:
		print("[connectx] FATAL: model warmup forward failed", flush=True)
		traceback.print_exc()
		raise


_warmup_model(_MODEL)

# Search budget. NN_SIMULATIONS is a hard upper bound; TIME_BUDGET is the real
# governor via the predictive cutoff in _mcts_move.
NN_SIMULATIONS = 200000
TIME_BUDGET = 1.9  # seconds of wall-clock per move (Kaggle per-step limit ~2s)
C_PUCT = 2.0

# Deterministic mode. When ``SEED`` is not None the agent is reproducible: each
# position derives its own RNG stream from ``SEED``. The wall-clock deadline is
# still enforced as a hard safety cap. Defaults from the CONNECTX_SEED env var.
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
	immediate win, else ``None``. Always correct -- a cheap shortcut, not a
	fallback."""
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


def _mcts_move(game, rows, columns, inarow, sims, deadline, model, mcts_seed):
	"""Run engine MCTS (net-guided) from ``game`` and return the most-visited
	legal column.

	``deadline`` is an absolute ``time.time()`` value (``None`` = no time limit).
	The loop stops *before* starting a simulation it estimates it cannot finish in
	time -- a predictive cutoff. ``sims`` is a hard upper bound. At least one
	simulation always runs so the visit counts are meaningful.
	"""
	mcts = Mcts(
		game,
		c_puct=C_PUCT,
		dirichlet_epsilon=0.0,  # no root noise during real play
		seed=mcts_seed,
	)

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
			policy, value = _nn_eval(model, leaf, rows, columns)
			mcts.expand_and_backprop(policy, value)
		done += 1

	visits = mcts.visit_counts()
	legal = game.legal_moves()
	return max(legal, key=lambda c: visits[c])


def act(observation, configuration) -> int:
	"""Choose a column to drop into for the current position.

	No fallbacks: on any error the full traceback is printed and re-raised so the
	failure is visible in Kaggle's agent logs instead of being masked."""
	# Start the clock first: the deadline covers *all* of act().
	t0 = time.time()
	try:
		columns = int(configuration.columns)
		rows = int(configuration.rows)
		inarow = int(configuration.inarow)
		board = list(observation.board)
		mark = int(observation.mark)

		legal = tool.legal_moves(board, columns)
		if not legal:
			raise RuntimeError("no legal moves available")

		# Immediate win / block: cheap and always correct.
		forced = _forced_move(board, mark, rows, columns, inarow, legal)
		if forced is not None:
			return forced

		if not _dims_ok(rows, columns, inarow):
			raise ValueError(
				f"unsupported board dims rows={rows} columns={columns} inarow={inarow}"
			)

		game = _reconstruct(board, rows, columns, inarow)
		if game is None:
			raise RuntimeError("failed to reconstruct board position")

		if SEED is not None:
			move_seed = _derive_seed(SEED, board, mark)
		else:
			move_seed = random.randrange(1 << 63)

		deadline = t0 + TIME_BUDGET
		move = _mcts_move(
			game, rows, columns, inarow, NN_SIMULATIONS, deadline, _MODEL, move_seed
		)
		if move not in legal:
			raise RuntimeError(f"search returned illegal move {move}; legal={legal}")
		return move
	except Exception:
		print("[connectx] FATAL error in act():", flush=True)
		traceback.print_exc()
		raise


# Kaggle loads the callable by name; expose both spellings.
agent = act

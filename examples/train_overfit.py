#!/usr/bin/env python3
"""Minimal Rosworldmodel training loop on ONE LeRobot trajectory (teaching / classroom).

Trains RwmFlowModel with flow matching on 8-step action chunks, optionally with
the three auxiliary world-model losses (video next-frame flow / self reconstruction /
per-view change map). Emits live artifacts for classroom visualization:
  <out>/metrics.jsonl   one JSON line per eval (per-head train/val losses, val ODE MSE,
                        a normalized action-chunk sample for plotting)
  <out>/status.json     heartbeat: state/step/pid/best (atomic writes)
  <out>/viz/step_N.png  3x2 pair panel: obs / next GT / recon / video head / change
Train/val split is temporal with a purge gap so no frame is shared by both splits.
NOT a generalization test: needs one episode (e.g. ~27 frames) of a LeRobot dataset.

Usage:
  python examples/train_overfit.py --data /path/to/lerobot_dataset --steps 600 \
      --viz_every 200 --out runs/teach_single_trajectory
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import imageio.v3 as iio
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.rwm import RwmFlowModel
from src.text_encoder import build_text_encoder

DEV = "cuda" if torch.cuda.is_available() else "cpu"
RES = 256
CHUNK = 8
CAM_KEYS = ["observation.images.base_0_rgb", "observation.images.left_wrist_0_rgb",
            "observation.images.right_wrist_0_rgb"]


def load_episode(root):
    info = json.load(open(os.path.join(root, "meta", "info.json")))
    tasks = pd.read_parquet(os.path.join(root, "meta", "tasks.parquet"))
    task = str(tasks.index[0]) if len(tasks) else "do the task"
    pq = sorted(glob.glob(os.path.join(root, "data", "**", "*.parquet"), recursive=True))[0]
    df = pd.read_parquet(pq)
    actions = np.array([np.asarray(a, dtype=np.float32) for a in df["action"]])  # [T,7]

    def read(cam):
        p = glob.glob(os.path.join(root, "videos", cam, "**", "*.mp4"), recursive=True)
        if not p:
            return None
        return iio.imread(p[0])  # [T,H,W,3]

    agent = read(CAM_KEYS[0])
    wrist = read(CAM_KEYS[1])
    if wrist is None or wrist.shape != agent.shape:
        wrist = agent
    T = min(len(actions), len(agent))
    return dict(actions=actions[:T], agent=agent[:T], wrist=wrist[:T], task=task,
                fps=info.get("fps"))


def prep_img(img):
    im = Image.fromarray(img).resize((RES, RES), Image.BILINEAR)
    t = torch.from_numpy(np.asarray(im)).float() / 255.0      # [H,W,3]
    return (t.permute(2, 0, 1) * 2.0 - 1.0)                    # [3,H,W] in [-1,1]


def build_windows(ep):
    """Per-sample tensors for every full action-chunk window."""
    A = torch.tensor(ep["actions"])                 # [T,7]
    T = A.shape[0]
    idx = list(range(T - CHUNK + 1))
    obs = torch.stack([torch.cat([prep_img(ep["agent"][t]), prep_img(ep["wrist"][t])]) for t in idx])
    nxt = torch.stack([torch.cat([prep_img(ep["agent"][t + 1]), prep_img(ep["wrist"][t + 1])]) for t in idx])
    return A, idx, obs, nxt


def change_target(obs, nxt):
    """Per-view mean |frame difference| normalized to [0,1]: [S,2,H,W]."""
    c = torch.empty(obs.shape[0], 2, obs.shape[2], obs.shape[3])
    for v in range(2):
        c[:, v] = (nxt[:, 3 * v:3 * (v + 1)] - obs[:, 3 * v:3 * (v + 1)]).abs().mean(1) / 2.0
    return c


def split_indices(S, val_frac):
    """Temporal split with purge: no frame appears in both train and val windows."""
    n_val = max(1, int(round(S * val_frac)))
    val_start = S - n_val
    train_end = val_start - CHUNK          # window t ends at frame t+CHUNK-1
    while train_end < 1 and n_val < S - 1:
        n_val -= 1
        val_start = S - n_val
        train_end = val_start - CHUNK
    return list(range(0, train_end + 1)), list(range(val_start, S))


def init_from_checkpoint(model, path):
    """Optional warm start from a train.py checkpoint (.pt) or a raw state dict."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and any(k in ckpt for k in ("ema_model_state_dict", "model_state_dict", "state_dict")):
        state = ckpt.get("ema_model_state_dict", ckpt.get("model_state_dict", ckpt.get("state_dict")))
    else:
        state = ckpt
    state = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in state.items()}

    own = model.state_dict()
    matched = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    missing = [k for k in own if k not in matched]
    unexpected = [k for k in state if k not in matched]
    model.load_state_dict(matched, strict=False)

    prefixes = ["encoder.", "action_decoder.", "video_decoder.", "self_decoder.", "change_decoder."]
    print(f"[init] {path}: loaded {len(matched)}/{len(own)} tensors")
    for p in prefixes:
        n_own = sum(k.startswith(p) for k in own)
        n_ok = sum(k.startswith(p) for k in matched)
        print(f"[init]   {p:<16} {n_ok:4d}/{n_own:<4d}")
    te_miss = [k for k in missing if not k.startswith("text_encoder.")]
    print(f"[init] missing(non-text)={len(te_miss)}  unexpected={len(unexpected)}")
    if te_miss:
        print(f"[init]   first missing: {te_miss[:5]}")
    if unexpected:
        print(f"[init]   first unexpected: {unexpected[:5]}")
    return len(matched), len(own)


def make_model(aux, text_encoder, action_dim, chunk):
    return RwmFlowModel(base_channels=48, channel_mults=(1, 2, 2, 4), num_res_blocks=1,
                        cond_dim=256, action_dim=action_dim, chunk_size=chunk,
                        text_encoder=text_encoder,
                        use_video_decoder=aux, use_self_decoder=aux, use_change_decoder=aux).to(DEV)


@torch.no_grad()
def predict_chunk_euler(model, obs, text_emb, num_ode_steps=10):
    """Deterministic flow-matching rollout from z=0 (mirrors RwmFlowModel.predict_action_chunk)."""
    b = obs.shape[0]
    _, z_vis = model.encoder(obs, text_emb)
    z = torch.zeros(b, model.chunk_size, model.action_dim, device=obs.device, dtype=obs.dtype)
    dt = 1.0 / num_ode_steps
    for step in range(num_ode_steps):
        sigma = obs.new_full((b,), float(step) / num_ode_steps)
        cond = text_emb + model.action_t_mlp(sigma)
        z = z + model.action_decoder(z, z_vis, cond) * dt
    return z.clamp(-1.0, 1.0)


@torch.no_grad()
def evaluate(model, batch, aux, weights, seed=1234):
    """Deterministic losses + ODE action MSE on one split."""
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    model.eval()
    B = batch["target"].shape[0]
    eps = torch.randn(batch["target"].shape, generator=g, device=DEV)
    sigma = torch.rand(B, generator=g, device=DEV)
    z = (1 - sigma)[:, None, None] * eps + sigma[:, None, None] * batch["target"]
    v_t = batch["target"] - eps
    tau = torch.rand(B, generator=g, device=DEV)
    eps_v = torch.randn(batch["nxt"].shape, generator=g, device=DEV)
    x_tau = (1 - tau)[:, None, None, None] * eps_v + tau[:, None, None, None] * batch["nxt"]
    vt_t = batch["nxt"] - eps_v

    out = model.forward(batch["obs"], z_sigma=z, action_sigma=sigma,
                        next_target=batch["nxt"],
                        video_tau=tau if aux else None, text_emb=batch["temb"],
                        compute_video=aux, compute_self_recon=aux, compute_change=aux)
    stats = {"action": F.mse_loss(out.action_flow, v_t).item()}
    if aux:
        stats["video"] = F.mse_loss(out.video_flow, vt_t).item()
        stats["self"] = F.mse_loss(out.self_recon, batch["obs"]).item()
        stats["change"] = F.mse_loss(out.change_pred, batch["change"]).item()
    stats["total"] = sum(w * stats[k] for k, w in weights.items())

    pred = predict_chunk_euler(model, batch["obs"], batch["temb"], num_ode_steps=10)
    stats["ode_mse"] = F.mse_loss(pred, batch["target"]).item()
    model.train()
    return stats, pred


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


class RunLog:
    """metrics.jsonl + atomic status.json for live monitoring."""

    def __init__(self, out, steps, aux, meta):
        self.out = out
        self.path = os.path.join(out, "metrics.jsonl")
        self.status_path = os.path.join(out, "status.json")
        self.steps = steps
        self.t0 = time.time()
        self.best = float("inf")
        with open(self.path, "a") as f:
            f.write(json.dumps({"type": "meta", "steps": steps, "aux": aux,
                                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "pid": os.getpid(), **meta}, ensure_ascii=False) + "\n")
        self._status("running", 0)

    def _status(self, state, step, **extra):
        write_json(self.status_path, {
            "state": state, "step": step, "steps": self.steps, "pid": os.getpid(),
            "updated_at": time.time(), "elapsed": round(time.time() - self.t0, 1),
            "best_val_ode": self.best if self.best < float("inf") else None, **extra})

    def eval(self, step, train_losses, val_losses, chunk=None):
        ode = val_losses["ode_mse"]
        self.best = min(self.best, ode)
        rec = {"type": "eval", "step": step, "elapsed": round(time.time() - self.t0, 1),
               "train": train_losses, "val": val_losses, "val_ode_mse": ode}
        if chunk is not None:
            rec["chunk"] = chunk
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        self._status("running", step)

    def done(self, final):
        with open(self.path, "a") as f:
            f.write(json.dumps({"type": "done", **final}) + "\n")
        self._status("done", self.steps)

    def error(self, msg):
        self._status("error", 0, error=str(msg)[:300])


def _to_rgb(t):
    a = t.detach().cpu().clamp(-1, 1).numpy()
    return np.asarray((a.transpose(1, 2, 0) * 0.5 + 0.5) * 255.0, dtype=np.uint8)


def _to_gray(t):
    a = t.detach().cpu().clamp(0, 1).numpy() * 255.0
    return np.repeat(np.asarray(a, dtype=np.uint8)[..., None], 3, axis=2)


@torch.no_grad()
def render_viz(model, batch, aux, out, step):
    """3x2 pair grid: rows = obs/next-frame GT, self-recon/video head, change pred/GT."""
    viz_dir = os.path.join(out, "viz")
    os.makedirs(viz_dir, exist_ok=True)
    model.eval()
    obs, nxt = batch["obs"][:1], batch["nxt"][:1]
    tau = torch.full((1,), 0.5, device=DEV)
    o = model.forward(obs, next_target=nxt, video_tau=tau, text_emb=batch["temb"][:1],
                      compute_action=False, compute_video=aux,
                      compute_self_recon=aux, compute_change=aux)
    model.train()

    pairs = [("obs agent/wrist", _to_rgb(obs[0, :3]), _to_rgb(obs[0, 3:])),
             ("goal GT", _to_rgb(nxt[0, :3]), _to_rgb(nxt[0, 3:]))]
    if aux:
        pairs += [("self-recon", _to_rgb(o.self_recon[0, :3]), _to_rgb(o.self_recon[0, 3:])),
                  ("video head (next)", _to_rgb(o.video_flow[0, :3]), _to_rgb(o.video_flow[0, 3:])),
                  ("change pred", _to_gray(o.change_pred[0, 0]), _to_gray(o.change_pred[0, 1])),
                  ("change GT", _to_gray(batch["change"][0, 0]), _to_gray(batch["change"][0, 1]))]

    ncol = 3
    nrow = (len(pairs) + ncol - 1) // ncol
    canvas = Image.new("RGB", (ncol * 2 * RES, nrow * RES), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    for i, (label, left, right) in enumerate(pairs):
        x, y = (i % ncol) * 2 * RES, (i // ncol) * RES
        canvas.paste(Image.fromarray(left), (x, y))
        canvas.paste(Image.fromarray(right), (x + RES, y))
        draw.rectangle([x + 4, y + 4, x + 4 + 10 * len(label), y + 20], fill=(0, 0, 0))
        draw.text((x + 8, y + 6), label, fill=(255, 255, 255))
    draw.text((8, 6), f"step {step}", fill=(255, 220, 0))
    path = os.path.join(viz_dir, f"step_{step:06d}.png")
    canvas.save(path)
    canvas.save(os.path.join(viz_dir, "latest.png"))
    return path


def main():
    global DEV
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ego_joint_smoke",
                    help="LeRobot-format single-trajectory dataset directory")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--viz_every", type=int, default=200)
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--aux", action=argparse.BooleanOptionalAction, default=True,
                    help="enable video/self-recon/change auxiliary losses")
    ap.add_argument("--w_video", type=float, default=1.0)
    ap.add_argument("--w_self", type=float, default=0.5)
    ap.add_argument("--w_change", type=float, default=0.5)
    ap.add_argument("--init_from", default="",
                    help="optional checkpoint (.pt) from train.py or raw state_dict")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/teach_single_trajectory")
    args = ap.parse_args()

    if args.device != "auto":
        DEV = args.device
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    print(f"device={DEV}  data={args.data}  aux={args.aux}", flush=True)

    run_log = None
    try:
        ep = load_episode(args.data)
        A, idx, obs, nxt = build_windows(ep)
        T = A.shape[0]
        print(f"frames={T}  action_dim={A.shape[1]}  fps={ep['fps']}  task='{ep['task']}'", flush=True)

        amin, amax = A.amin(0), A.amax(0)
        span = (amax - amin).clamp(min=1e-6)
        An = (2.0 * (A - amin) / span - 1.0)            # [T,7] in [-1,1]
        json.dump({"min": amin.tolist(), "max": amax.tolist()}, open(os.path.join(args.out, "action_scale.json"), "w"))
        write_json(os.path.join(args.out, "config.json"), {"args": vars(args), "task": ep["task"], "frames": T})
        targets = torch.stack([An[t:t + CHUNK] for t in idx])    # [S,8,7]
        change = change_target(obs, nxt)                         # [S,2,256,256]

        tr_idx, va_idx = split_indices(len(idx), args.val_frac)
        print(f"split: train windows {tr_idx[0]}..{tr_idx[-1]} (frames {tr_idx[0]}..{tr_idx[-1]+CHUNK-1}), "
              f"val windows {va_idx[0]}..{va_idx[-1]} (frames {va_idx[0]}..{va_idx[-1]+CHUNK-1}), no frame overlap",
              flush=True)

        te = build_text_encoder("t5", cond_dim=256).to(DEV).eval()
        for p in te.parameters():
            p.requires_grad = False
        with torch.no_grad():
            temb1 = te([ep["task"]])                    # [1,256]

        def batch_of(sel):
            n = len(sel)
            s = torch.tensor(sel)
            return {k: v.to(DEV) for k, v in dict(
                obs=obs[s], nxt=nxt[s], target=targets[s], change=change[s],
                temb=temb1.expand(n, -1).contiguous()).items()}

        train_b, val_b = batch_of(tr_idx), batch_of(va_idx)

        model = make_model(args.aux, te, A.shape[1], CHUNK)
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"trainable params: {n_trainable/1e6:.3f} M", flush=True)
        if args.init_from:
            init_from_checkpoint(model, args.init_from)
        model.train()

        run_log = RunLog(args.out, args.steps, args.aux,
                         meta={"task": ep["task"], "frames": T,
                               "train_windows": len(tr_idx), "val_windows": len(va_idx),
                               "dims": [f"j{i+1}" for i in range(A.shape[1] - 1)] + ["grip"]})
        render_viz(model, val_b, args.aux, args.out, 0)

        weights = {"action": 1.0, "video": args.w_video, "self": args.w_self, "change": args.w_change}
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

        def train_step(b):
            B = b["target"].shape[0]
            eps = torch.randn_like(b["target"])
            sigma = torch.rand(B, device=DEV)
            z = (1 - sigma)[:, None, None] * eps + sigma[:, None, None] * b["target"]
            v_t = b["target"] - eps
            tau = torch.rand(B, device=DEV)
            eps_v = torch.randn_like(b["nxt"])
            x_tau = (1 - tau)[:, None, None, None] * eps_v + tau[:, None, None, None] * b["nxt"]
            vt_t = b["nxt"] - eps_v
            out = model.forward(b["obs"], z_sigma=z, action_sigma=sigma,
                                next_target=b["nxt"],
                                video_tau=tau if args.aux else None, text_emb=b["temb"],
                                compute_video=args.aux, compute_self_recon=args.aux,
                                compute_change=args.aux)
            d = {"action": F.mse_loss(out.action_flow, v_t)}
            if args.aux:
                d["video"] = F.mse_loss(out.video_flow, vt_t)
                d["self"] = F.mse_loss(out.self_recon, b["obs"])
                d["change"] = F.mse_loss(out.change_pred, b["change"])
            loss = sum(weights[k] * d[k] for k in d)
            opt.zero_grad()
            loss.backward()
            opt.step()
            return {k: v.item() for k, v in d.items()}

        t0 = time.time()
        best = {"val_ode": float("inf"), "step": 0}
        for step in range(1, args.steps + 1):
            d = train_step(train_b)
            if step % args.log_every == 0 or step == 1:
                vs, vpred = evaluate(model, val_b, args.aux, weights)
                chunk = {"pred": vpred[0].tolist(), "target": val_b["target"][0].tolist()}
                run_log.eval(step, d, vs, chunk)
                msg = " ".join(f"{k}={v:.4f}" for k, v in d.items())
                vmsg = " ".join(f"{k}={v:.4f}" for k, v in vs.items())
                print(f"  step {step:4d}  train[{msg}]  val[{vmsg}]  ({time.time()-t0:.1f}s)", flush=True)
                if vs["ode_mse"] < best["val_ode"]:
                    best = {"val_ode": vs["ode_mse"], "step": step}
                    torch.save({k: v for k, v in model.state_dict().items()
                                if not k.startswith("text_encoder.")},
                               os.path.join(args.out, "policy_best.pt"))
            if args.viz_every > 0 and step % args.viz_every == 0:
                render_viz(model, val_b, args.aux, args.out, step)

        tr_s, tr_pred = evaluate(model, train_b, args.aux, weights)
        va_s, va_pred = evaluate(model, val_b, args.aux, weights)
        for name, s in (("train", tr_s), ("val", va_s)):
            print(f"[{name}] " + "  ".join(f"{k}={v:.5f}" for k, v in s.items()), flush=True)
        pd_den = (tr_pred + 1) / 2 * span.to(DEV) + amin.to(DEV)
        tg_den = (train_b["target"] + 1) / 2 * span.to(DEV) + amin.to(DEV)
        print(f"[train] denormalized ODE MSE={F.mse_loss(pd_den, tg_den).item():.3f} (joint-deg/gripper)", flush=True)
        print("[sample] target chunk[0,0] :", np.round(tg_den[0, 0].cpu().numpy(), 2))
        print("[sample] pred   chunk[0,0] :", np.round(pd_den[0, 0].cpu().numpy(), 2))
        print(f"best val ODE MSE={best['val_ode']:.5f} at step {best['step']}", flush=True)

        sd = {k: v for k, v in model.state_dict().items() if not k.startswith("text_encoder.")}
        torch.save(sd, os.path.join(args.out, "policy_final.pt"))
        run_summary = dict(args=vars(args), frames=T, chunk=CHUNK,
                           train_windows=tr_idx, val_windows=va_idx,
                           weights=weights, final_train=tr_s, final_val=va_s,
                           best=best, elapsed_s=round(time.time() - t0, 1))
        write_json(os.path.join(args.out, "run_summary.json"), run_summary)
        run_log.done({"final_train": tr_s, "final_val": va_s, "best": best,
                      "elapsed_s": round(time.time() - t0, 1)})
        print(f"saved -> {args.out}/policy_final.pt  run_summary.json", flush=True)
    except Exception as e:
        if run_log is not None:
            run_log.error(repr(e))
        raise


if __name__ == "__main__":
    main()

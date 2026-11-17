"""13단계 다시 (11/11): 홀드가 도움인지 방해인지 제대로 가리기

- --feat old --arch flat : 12차시와 똑같은 방식(같은 색 10 + 아무거나 4, 펼쳐 붙이기). 학습 창 오차도 같이 재려고 다시 돌림
- --feat none            : 뼈대만 (12차시와 같음). 학습 창 오차도 같이
- --feat wide --arch set : 넓힌 후보 24개(hold_features_wide.py)를 '홀드마다 같은 작은 신경망'(9+4 → 64 → 64 → 16)에 넣고
                           손발마다 평균·최대로 합쳐 128개 값으로 뼈대 뒤에 붙임. 후보 순서·칸 자리에 의미 없음
                           학습 때 후보를 하나씩 30% 확률로 빼고, 창의 10%는 홀드를 통째로 뺌 (홀드 없이도 맞히게)
- --feat wide_fake       : 위와 똑같은데 맵이 '다른 벽의 진짜 맵' (대조군). 진짜 맵이 이보다 나아야 홀드 정보가 쓸모 있는 것
- 뼈대 쪽(MLP 512×2, dropout 0.5, wd 1e-2, lr 1e-4, Huber 0.1, batch 512, 조기 종료 8번, 최대 150번, 좌우 뒤집기)은 설정 F 그대로
- 창: train_hold.py --set full 과 같은 65,769개 (129개 영상), 검증 조각 5개
- 조각마다 가장 좋던 상태로 **학습 창 오차**(뒤집기·dropout 없이)도 잼 → 학습 창과 검증 창 차이 = 얼마나 학습 데이터에만 맞았나

결과: out/train13b/<feat>_<arch>_s<seed>/ oof_pred.npz, fold_log.csv, score.txt (조각마다 학습 창·검증 창 오차)
실행: C:\\ssafy\\ai\\.venv\\Scripts\\python.exe scripts\\continuous2d\\train_hold2.py --feat wide --arch set --seed 0
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_hold import hold_flip, save_atomic, select  # noqa: E402
from train_mlp import BATCH, BODY, MAIN, MAX_EPOCH, MLP, PATIENCE, features, flip, masked_loss, mpjpe  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
T10, HM, OUT = ROOT / "out" / "train10", ROOT / "out" / "hold_maps", ROOT / "out" / "train13b"
FEAT = {"old": "hold_feat.npz", "wide": "hold_feat_wide.npz", "wide_fake": "hold_feat_wide_fake.npz",
        "wide_orcolor": "hold_feat_wide_orcolor.npz", "wide_orroute": "hold_feat_wide_orroute.npz"}  # or* = 상한 (반칙)
CONT = [0, 1, 2, 3, 5]  # 넓힌 특징에서 표준화할 연속값: dx, dy, 거리, 크기, ΔE


class HoldSet(nn.Module):
    def __init__(self, f, hid=64, out=16):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(f + 4, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, out))
        self.d_out = 4 * 2 * out

    def forward(self, h, valid):
        b, _, k, _ = h.shape
        oh = torch.eye(4, device=h.device)[None, :, None, :].expand(b, 4, k, 4)
        z = self.phi(torch.cat([h, oh], -1))
        m = valid[..., None].float()
        cnt = m.sum(2)
        mean = (z * m).sum(2) / cnt.clamp(min=1)
        mx = torch.where(valid[..., None], z, torch.full_like(z, -1e4)).max(2).values
        mx = torch.where(cnt > 0, mx, torch.zeros_like(mx))
        return torch.cat([mean, mx], -1).flatten(1)


class SetNet(nn.Module):
    def __init__(self, d_bone, d_out, f):
        super().__init__()
        self.hs = HoldSet(f)
        self.mlp = MLP(d_bone + self.hs.d_out, d_out, 512, 2, 0.5)

    def forward(self, xb, h, valid):
        return self.mlp(torch.cat([xb, self.hs(h, valid)], 1))


def predict(model, arch, x, h, v, rows):
    out = []
    with torch.no_grad():
        for b in range(0, len(rows), 4096):
            r = rows[b:b + 4096]
            out.append(model(x[r], h[r], v[r]) if arch == "set" else model(x[r]))
    return torch.cat(out)


def run_fold(f, pos31, tgt, mask, fold, hold, args, dev, vidt):
    tri = torch.from_numpy(np.flatnonzero(fold != f)).to(dev)
    vai = torch.from_numpy(np.flatnonzero(fold == f)).to(dev)
    x, last = features(pos31), pos31[:, -1]
    delta = tgt - last[:, None]
    xf, deltaf = features(flip(pos31)), flip(delta)
    h = hf = v = vf = None
    if hold is not None and args.arch == "flat":
        x = torch.cat([x, hold.flatten(1)], 1)
        xf = torch.cat([xf, hold_flip(hold).flatten(1)], 1)
    both = torch.cat([x[tri], xf[tri]])
    mu, sd = both.mean(0), both.std(0)
    sd = torch.where(sd < 1e-3, torch.ones_like(sd), sd)
    del both
    x, xf = (x - mu) / sd, (xf - mu) / sd
    if hold is not None and args.arch == "set":
        h, hf = hold.clone(), hold_flip(hold)
        v, vf = h[..., -1] > 0, hf[..., -1] > 0
        pool = torch.cat([h[tri][v[tri]], hf[tri][vf[tri]]])[:, CONT]
        hm, hs = pool.mean(0), pool.std(0).clamp(min=1e-3)
        for a, va in ((h, v), (hf, vf)):
            a[..., CONT] = torch.where(va[..., None], (a[..., CONT] - hm) / hs, torch.zeros_like(a[..., CONT]))
        del pool
    torch.manual_seed(args.seed + f)
    d_out = delta[0].numel()
    model = (SetNet(x.shape[1], d_out, hold.shape[-1]) if args.arch == "set" else MLP(x.shape[1], d_out, 512, 2, 0.5)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    shape = delta.shape[1:]
    best, best_ep, best_state, log, bad = 1e9, 0, None, [], 0
    for ep in range(1, MAX_EPOCH + 1):
        model.train()
        perm = tri[torch.randperm(len(tri), device=dev)]
        tl = 0.0
        for b in range(0, len(perm), BATCH):
            idx = perm[b:b + BATCH]
            fl = torch.rand(len(idx), device=dev) < 0.5
            xb = torch.where(fl[:, None], xf[idx], x[idx])
            db = torch.where(fl[:, None, None, None], deltaf[idx], delta[idx])
            if args.arch == "set":
                hb = torch.where(fl[:, None, None, None], hf[idx], h[idx])
                vb = torch.where(fl[:, None, None], vf[idx], v[idx])
                vb = vb & (torch.rand(vb.shape, device=dev) >= args.hdrop) & (torch.rand(len(idx), 1, 1, device=dev) >= 0.1)
                out = model(xb, hb, vb)
            else:
                out = model(xb)
            loss = masked_loss(out.view(-1, *shape), db, mask[idx].float(), "huber", 0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * len(idx)
        model.eval()
        pv = predict(model, args.arch, x, h, v, vai).view(-1, *shape) + last[vai][:, None]
        body = mpjpe(pv[:, :, :23], tgt[vai][:, :, :23], mask[vai], BODY)
        score = body[MAIN].mean()
        log.append((f, ep, tl / len(tri), *map(float, body), float(score)))
        if score < best - 1e-5:
            best, best_ep, bad = score, ep, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    pv = predict(model, args.arch, x, h, v, vai).view(-1, *shape) + last[vai][:, None]
    pt = predict(model, args.arch, x, h, v, tri).view(-1, *shape) + last[tri][:, None]
    tr_body = mpjpe(pt[:, :, :23], tgt[tri][:, :, :23], mask[tri], BODY)
    va_body = mpjpe(pv[:, :, :23], tgt[vai][:, :, :23], mask[vai], BODY)
    # 홀드 바꿔 넣기: 같은 묶음(학습 창 / 검증 창) 안에서 다른 영상 창의 홀드 숫자로 바꿨을 때 오차 (뼈대는 그대로)
    perm = np.full(2, np.nan)
    probe = np.full((2, 3), np.nan)  # [학습 창, 검증 창] × [홀드 중립일 때 1초 오차, 바꿔 넣을 때 예측 이동, 중립일 때 예측 이동]
    if hold is not None:
        g = torch.Generator(device="cpu").manual_seed(args.seed + f)

        def pred_with(r, p):
            """p = 홀드를 가져올 창 (None 이면 중립: 펼친 방식은 표준화한 값 0 = 학습 평균, 홀드별 방식은 후보 없음)"""
            out = []
            with torch.no_grad():
                for b in range(0, len(r), 4096):
                    rr = r[b:b + 4096]
                    if args.arch == "flat":
                        nh = hold[0].numel()
                        xp = x[rr].clone()
                        xp[:, -nh:] = 0 if p is None else x[p[b:b + 4096]][:, -nh:]
                        out.append(model(xp))
                    elif p is None:
                        out.append(model(x[rr], h[rr], torch.zeros_like(v[rr])))
                    else:
                        out.append(model(x[rr], h[p[b:b + 4096]], v[p[b:b + 4096]]))
            return torch.cat(out).view(-1, *shape) + last[r][:, None]

        def move(a, b):
            return (a[:, 3, :17] - b[:, 3, :17]).norm(dim=-1).mean().item()

        for k, rows in enumerate((tri, vai)):
            r = rows.cpu()
            p = r[torch.randperm(len(r), generator=g)]
            for _ in range(5):  # 같은 영상에 걸린 것만 다시 섞기
                bad = vidt[r] == vidt[p]
                if not bad.any():
                    break
                p[bad] = r[bad][torch.randperm(int(bad.sum()), generator=g)]
            r, p = r.to(dev), p.to(dev)
            real, sw, zero = pred_with(r, r), pred_with(r, p), pred_with(r, None)
            perm[k] = mpjpe(sw[:, :, :23], tgt[r][:, :, :23], mask[r], BODY)[3]
            probe[k] = [mpjpe(zero[:, :, :23], tgt[r][:, :, :23], mask[r], BODY)[3], move(real, sw), move(real, zero)]
    return vai.cpu().numpy(), pv.cpu().numpy(), best_ep, log, tr_body, va_body, perm, probe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", choices=["none", "old", "wide", "wide_fake", "wide_orcolor", "wide_orroute"], required=True)
    ap.add_argument("--arch", choices=["flat", "set"], default="flat")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hdrop", type=float, default=0.3)
    args = ap.parse_args()
    if args.feat.startswith("wide"):
        assert args.arch == "set"
    name = f"{args.feat}_{args.arch}_s{args.seed}"
    out = OUT / name
    (out / "folds").mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(T10 / "front_trainval.npz")
    idx = select(d, np.load(HM / "hold_feat.npz"), "full")
    pos31 = torch.from_numpy(d["pos31"][idx]).to(dev)
    tgt = torch.from_numpy(d["target"][idx]).to(dev)
    mask = torch.from_numpy(d["mask"][idx]).to(dev)
    fold = d["fold"][idx]
    hold = None
    if args.feat != "none":
        hz = np.load(HM / FEAT[args.feat])
        assert hz["has_map"][idx].all()
        hold = torch.from_numpy(hz["feat"][idx]).to(dev)
    vidt = torch.from_numpy(d["vid"][idx])
    oof = np.zeros(tgt.shape, np.float32)
    rows, logs, t0 = [], [], time.time()
    for f in range(1, 6):
        fp = out / "folds" / f"fold{f}.npz"
        if fp.exists() and "probe" in np.load(fp).files:
            z = np.load(fp)
            va, pv, ep, log, trb, vab, perm, probe = (z["va"], z["pv"], int(z["ep"]), [tuple(r) for r in z["log"]],
                                                      z["tr"], z["vab"], z["perm"], z["probe"])
        else:
            va, pv, ep, log, trb, vab, perm, probe = run_fold(f, pos31, tgt, mask, fold, hold, args, dev, vidt)
            save_atomic(fp, lambda fh: np.savez_compressed(fh, va=va, pv=pv, ep=ep, log=np.array(log, float), tr=trb, vab=vab,
                                                           perm=perm, probe=probe))
        oof[va] = pv
        logs += log
        rows.append((f, ep, trb, vab, perm, probe))
        print(f"{name} 조각{f}: 가장 좋던 학습 횟수 {ep}, 학습 창 1초 {trb[3]:.3f} (홀드 바꾸면 {perm[0]:.3f}), "
              f"검증 창 1초 {vab[3]:.3f} (홀드 바꾸면 {perm[1]:.3f}), {time.time() - t0:.0f}초", flush=True)
    save_atomic(out / "oof_pred.npz", lambda fh: np.savez_compressed(fh, pred=oof, idx=idx))
    csv = "fold,epoch,train_loss,body3,body8,body15,body30,main\n" + "".join(
        f"{int(r[0])},{int(r[1])}," + ",".join(f"{q:.5f}" for q in r[2:]) + "\n" for r in logs)
    save_atomic(out / "fold_log.csv", lambda fh: fh.write(csv.encode("utf-8-sig")))
    tr = np.array([r[2] for r in rows])
    va = np.array([r[3] for r in rows])
    lines = [f"{name}: 창 {len(idx)}개, 가장 좋던 학습 횟수 {[r[1] for r in rows]}",
             "관절 평균 위치 오차 (3·8·15·30장 뒤), 조각 5개 평균",
             "  학습 창 " + "  ".join(f"{q:.3f}" for q in tr.mean(0)),
             "  검증 창 " + "  ".join(f"{q:.3f}" for q in va.mean(0)),
             "  1초 차이(검증 − 학습) 조각별 " + " ".join(f"{q:.3f}" for q in va[:, 3] - tr[:, 3])]
    pm = np.array([r[4] for r in rows])
    if not np.isnan(pm).all():
        lines += ["홀드를 다른 영상 창 것으로 바꿔 넣었을 때 1초 오차 (뼈대는 그대로), 조각 5개 평균",
                  f"  학습 창 {tr[:, 3].mean():.3f} → {pm[:, 0].mean():.3f} ({pm[:, 0].mean() - tr[:, 3].mean():+.3f}), 조각별 "
                  + " ".join(f"{q:+.3f}" for q in pm[:, 0] - tr[:, 3]),
                  f"  검증 창 {va[:, 3].mean():.3f} → {pm[:, 1].mean():.3f} ({pm[:, 1].mean() - va[:, 3].mean():+.3f}), 조각별 "
                  + " ".join(f"{q:+.3f}" for q in pm[:, 1] - va[:, 3])]
        pb = np.array([r[5] for r in rows])  # (5, 2, 3)
        lines += ["홀드를 중립(학습 평균, 홀드별 방식은 후보 없음)으로 넣었을 때 1초 오차, 조각 5개 평균",
                  f"  학습 창 {tr[:, 3].mean():.3f} → {pb[:, 0, 0].mean():.3f} ({pb[:, 0, 0].mean() - tr[:, 3].mean():+.3f}), 조각별 "
                  + " ".join(f"{q:+.3f}" for q in pb[:, 0, 0] - tr[:, 3]),
                  f"  검증 창 {va[:, 3].mean():.3f} → {pb[:, 1, 0].mean():.3f} ({pb[:, 1, 0].mean() - va[:, 3].mean():+.3f}), 조각별 "
                  + " ".join(f"{q:+.3f}" for q in pb[:, 1, 0] - va[:, 3]),
                  "홀드 때문에 1초 뒤 예측이 움직인 거리 (몸 17점 평균, 몸통 단위)",
                  f"  다른 영상 홀드로 바꿀 때: 학습 창 {pb[:, 0, 1].mean():.3f}, 검증 창 {pb[:, 1, 1].mean():.3f}",
                  f"  중립으로 바꿀 때: 학습 창 {pb[:, 0, 2].mean():.3f}, 검증 창 {pb[:, 1, 2].mean():.3f}"]
    save_atomic(out / "score.txt", lambda fh: fh.write("\n".join(lines).encode("utf-8")))
    print("\n".join(lines))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

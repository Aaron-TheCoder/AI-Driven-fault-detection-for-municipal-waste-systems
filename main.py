import os, sys, zipfile, argparse, warnings, json
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# -----------------------------------
# Paths
# -----------------------------------
ART = Path("./artifacts"); (ART/"plots").mkdir(parents=True, exist_ok=True)
DATA = Path("./data"); (ART/"vision").mkdir(parents=True, exist_ok=True)

# RNN 
torch.backends.cudnn.enabled = False

# -----------------------------------
# Args
# -----------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="SCADA flow leak detection (+ optional YOLOv8) with seasonal adjustment and unified inference")
    ap.add_argument("--mode", choices=["train","infer"], default="train", help="train = full pipeline; infer = unified image+season+flow scoring")

    # TRAIN/EVAL args
    ap.add_argument("--batadal_train", required=True, help="CSV path (dataset03 - normal)")
    ap.add_argument("--batadal_eval",  help="CSV path (dataset04 - events) [required for mode=train]")
    ap.add_argument("--roboflow_zip",  default=None, help="Roboflow YOLOv8 zip (optional)")
    ap.add_argument("--yolo_epochs",   type=int, default=5)

    ap.add_argument("--seq_len",       type=int, default=24)
    ap.add_argument("--batch_size",    type=int, default=64)
    ap.add_argument("--epochs",        type=int, default=5)

    ap.add_argument("--season_mode",   choices=["default","auto","csv"], default="default")
    ap.add_argument("--season_csv",    default=None)

    ap.add_argument("--force_cpu",     action="store_true", help="Run on CPU even if CUDA is available")

    # Feature selection knobs
    ap.add_argument("--feature_prefixes", default=None, help="Comma-separated prefixes to keep (e.g. 'L_T,F_,P_')")
    ap.add_argument("--feature_names", default=None, help="Comma-separated explicit feature names to use (must exist in both files)")

    # INFER mode args (unified inference)
    ap.add_argument("--inference_image",   default=None, help="Path to image to score (optional)")
    ap.add_argument("--inference_weights", default=None, help="Path to YOLOv8 weights (best.pt) for vision scoring")
    ap.add_argument("--inference_flow",    type=float,   default=None, help="Observed flow rate at decision time (required for infer)")
    ap.add_argument("--vision_weight",     type=float,   default=0.4, help="Weight for vision (0..1). Flow weight = 1 - vision_weight")
    ap.add_argument("--infer_season",      default=None, help="Season for infer mode (1-12 or name, e.g., jan)")
    ap.add_argument("--season_json",       default=None, help="Optional JSON file with {month: weight} overrides")
    ap.add_argument("--inference_out",     default="artifacts/unified_inference.json", help="Where to save the JSON report")

    return ap.parse_args()

# -----------------------------------
# CSV robust reading / cleaning
# -----------------------------------
def _read_csv_any(path):
    return pd.read_csv(path, sep=None, engine="python", encoding_errors="ignore")

def _normalize_columns(df):
    df = df.copy()
    df.columns = [c.strip().strip('"').strip("'") for c in df.columns]
    return df

def _ensure_timestamp(df):
    df = df.copy()
    cands = [c for c in df.columns if c.lower() in ("timestamp","time","datetime","date","idx","index")]
    if cands:
        ts = cands[0]
        df[ts] = pd.to_datetime(df[ts], errors="coerce")
        if df[ts].isna().all():
            df["timestamp"] = pd.date_range("2016-01-01", periods=len(df), freq="H")
        else:
            if ts != "timestamp":
                df.rename(columns={ts:"timestamp"}, inplace=True)
    else:
        df["timestamp"] = pd.date_range("2016-01-01", periods=len(df), freq="H")
    return df.sort_values("timestamp").reset_index(drop=True)

def _coerce_numeric(df, skip=("timestamp",)):
    df = df.copy()
    for c in df.columns:
        if c in skip: continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            s = df[c].astype(str)
            s = s.str.replace(",", ".", regex=False)
            s = s.str.replace(r"[^0-9eE+\-\.]", "", regex=True)
            df[c] = pd.to_numeric(s, errors="coerce")
    return df

def _drop_flag_like(cols):
    bad = set()
    for c in cols:
        cu = c.upper()
        if cu == "ATT_FLAG" or cu.startswith("ATT"):  # drop labels
            bad.add(c)
    return [c for c in cols if c not in bad]

def load_csv_safely(path):
    df = _read_csv_any(path)
    df = _normalize_columns(df)
    df = _ensure_timestamp(df)
    df = _coerce_numeric(df)
    numeric_cols = [c for c in df.columns if c!="timestamp" and pd.api.types.is_numeric_dtype(df[c])]
    numeric_cols = _drop_flag_like(numeric_cols)
    return df[["timestamp"] + numeric_cols].copy(), numeric_cols

# -----------------------------------
# Feature alignment
# -----------------------------------
def _norm_name(s: str) -> str:
    return s.strip().strip('"').strip("'").upper()

def align_common_features(train_df, eval_df, train_cols, eval_cols, feature_prefixes=None, feature_names=None):
    # Explicit list wins
    if feature_names:
        wanted = [w.strip() for w in feature_names.split(",") if w.strip()]
        tmap = {_norm_name(c): c for c in train_cols}
        emap = {_norm_name(c): c for c in eval_cols}
        keep = []
        for w in wanted:
            wn = _norm_name(w)
            if wn in tmap and wn in emap:
                if tmap[wn] != emap[wn] and emap[wn] in eval_df.columns:
                    eval_df.rename(columns={emap[wn]: tmap[wn]}, inplace=True)
                keep.append(tmap[wn])
        keep = [c for c in keep if c in train_df.columns and c in eval_df.columns]
        return keep

    # Prefix filtering if provided
    tcols, ecols = list(train_cols), list(eval_cols)
    if feature_prefixes:
        prefs = [p.strip() for p in feature_prefixes.split(",") if p.strip()]
        def _pref_keep(cols):
            out=[]
            for c in cols:
                for p in prefs:
                    if c.startswith(p) or c.upper().startswith(p.upper()):
                        out.append(c); break
            return out
        tcols = _pref_keep(tcols)
        ecols = _pref_keep(ecols)

    tmap = {_norm_name(c): c for c in tcols}
    emap = {_norm_name(c): c for c in ecols}
    overlap_keys = sorted(list(set(tmap.keys()) & set(emap.keys())))
    keep = []
    for k in overlap_keys:
        tname, ename = tmap[k], emap[k]
        if tname != ename and ename in eval_df.columns:
            eval_df.rename(columns={ename: tname}, inplace=True)
        keep.append(tname)

    valid = []
    for c in keep:
        if c in train_df.columns and c in eval_df.columns:
            if train_df[c].notna().sum() > 0 and eval_df[c].notna().sum() > 0:
                valid.append(c)
    return valid

# -----------------------------------
# Seasonal weights
# -----------------------------------
def get_default_seasonal_weights():
    return {12:1.25, 1:1.25, 2:1.25, 6:1.15, 7:1.15, 8:1.15,
            3:1.00, 4:1.00, 5:1.00, 9:1.00, 10:1.00, 11:1.00}

def get_seasonal_weights_csv(path):
    w = pd.read_csv(path)
    w.columns = [c.lower() for c in w.columns]
    assert "month" in w.columns and "weight" in w.columns, "season_csv must have columns: month,weight"
    return {int(r["month"]): float(r["weight"]) for _, r in w.iterrows()}

def infer_seasonal_weights_from_baseline(baseline_df, cols):
    if len(cols) == 0:
        return get_default_seasonal_weights()
    df = baseline_df[["timestamp"] + cols].copy().set_index("timestamp")
    ma = df.rolling(24, min_periods=1).mean()
    resid = (df - ma).abs()
    resid["month"] = resid.index.month
    month_mean = resid.groupby("month")[cols].mean().mean(axis=1)
    m_min, m_max = month_mean.min(), month_mean.max()
    if m_max - m_min < 1e-12:
        return get_default_seasonal_weights()
    w = 1.0 + 0.3 * (month_mean - m_min) / (m_max - m_min)
    return {int(k): float(v) for k, v in w.to_dict().items()}

# -----------------------------------
# LSTM forecaster (TRAIN mode)
# -----------------------------------
class SeqDataset(Dataset):
    def __init__(self, df, cols, seq_len=24):
        self.cols = cols; self.seq_len = seq_len
        self.X = df[cols].values.astype(np.float32)
    def __len__(self):
        return max(0, len(self.X) - self.seq_len - 1)
    def __getitem__(self, i):
        x = self.X[i:i+self.seq_len]
        y = self.X[i+self.seq_len]
        return torch.tensor(x), torch.tensor(y)

class LSTMForecaster(nn.Module):
    def __init__(self, n_features, hidden=64, layers=1):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True)
        self.out  = nn.Linear(hidden, n_features)
    def forward(self, x):
        y,_ = self.lstm(x)
        return self.out(y[:,-1])

def fit_lstm(train_df, cols, seq_len=24, epochs=5, batch_size=64, device=None):
    if len(cols) == 0:
        raise ValueError("No aligned numeric sensor columns found. Try --feature_prefixes or --feature_names.")
    device = device or torch.device("cpu")
    mu = train_df[cols].mean()
    sd = train_df[cols].std().replace(0,1)
    dfz = train_df.copy(); dfz[cols] = (dfz[cols]-mu)/sd

    ds = SeqDataset(dfz, cols, seq_len=seq_len)
    if len(ds) == 0:
        raise ValueError("Not enough rows to create sequences. Reduce --seq_len.")
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)

    model = LSTMForecaster(n_features=len(cols)).to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.MSELoss()
    for ep in range(epochs):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
    return model, mu, sd

def forecast_and_anomaly(model, mu, sd, eval_df, cols, seq_len=24, device=None):
    device = device or torch.device("cpu")
    dfz = eval_df.copy(); dfz[cols] = (dfz[cols]-mu)/sd
    X = dfz[cols].values.astype(np.float32)
    preds, errs = [], []
    with torch.no_grad():
        for i in range(len(X)-seq_len-1):
            xb = torch.tensor(X[i:i+seq_len]).unsqueeze(0).to(device)
            y  = torch.tensor(X[i+seq_len]).to(device)
            yhat = model(xb)[0].cpu().numpy()
            e = (y.cpu().numpy() - yhat)
            preds.append(yhat)
            errs.append(float(np.sqrt((e**2).mean())))
    ts = eval_df["timestamp"].iloc[seq_len:seq_len+len(preds)].reset_index(drop=True)
    out = pd.DataFrame({"timestamp": ts, "anomaly_raw": errs})
    if len(out) == 0:
        raise ValueError("Not enough evaluation rows after seq_len offset.")
    p95 = np.percentile(out["anomaly_raw"], 95)
    if p95 <= 1e-8: p95 = out["anomaly_raw"].max() + 1e-6
    out["anomaly_norm"] = (out["anomaly_raw"] / p95).clip(0,1)
    return out

# -----------------------------------
# Seasonal adjustment & reporting
# -----------------------------------
def apply_seasonal_adjustment(scores_df, seasonal_weights):
    s = scores_df.copy()
    s["month"] = s["timestamp"].dt.month
    s["season_weight"] = s["month"].map(seasonal_weights).fillna(1.0)
    base_prob = 1/(1+np.exp(-5*(s["anomaly_norm"]-0.5)))
    s["leak_prob"] = (base_prob * s["season_weight"]).clip(0,1)
    return s[["timestamp","anomaly_norm","season_weight","leak_prob"]]

def save_plots(eval_df, cols, scores_df):
    # leak probability plot
    fig2, ax2 = plt.subplots(figsize=(12,3.2))
    scores_df.set_index("timestamp")["leak_prob"].plot(ax=ax2, linewidth=1.5)
    ax2.set_title("Leak Probability (seasonally adjusted)")
    ax2.set_ylim(0,1); ax2.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(ART/"plots"/"leak_probability.png", dpi=160); plt.close()

    # representative signal if available
    if len(cols) >= 1:
        rep = cols[0]
        series = eval_df.set_index("timestamp")[rep]
        fig, ax = plt.subplots(figsize=(12,4))
        series.plot(ax=ax, linewidth=1, label=f"{rep} (actual)")
        series.rolling(24, min_periods=1).mean().plot(ax=ax, linewidth=1.5, label="24h MA")
        ax.set_title("Flow (representative) with 24h moving average")
        ax.legend(); ax.grid(True, alpha=0.3)
        plt.tight_layout(); plt.savefig(ART/"plots"/"flow_forecast_vs_actual.png", dpi=160); plt.close()

def top_suspicious_windows(scores_df, window_h=6, topk=10):
    s = scores_df.set_index("timestamp")
    roll = s["leak_prob"].rolling(f"{window_h}H").mean().dropna()
    top = roll.sort_values(ascending=False).head(topk)
    return pd.DataFrame({"window_end": top.index, f"mean_leak_prob_{window_h}h": top.values})

# -----------------------------------
# YOLOv8 helpers
# -----------------------------------
def ensure_ultralytics():
    try:
        import ultralytics  # noqa
        return True
    except Exception:
        print("[Vision] ultralytics not installed. Install with: pip install ultralytics")
        return False

def unzip_roboflow_zip(zip_path, out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(out_dir)
    yamls = list(out_dir.rglob("data.yaml"))
    if not yamls:
        raise RuntimeError("data.yaml not found inside the Roboflow zip. Export YOLOv8 format.")
    return yamls[0].parent

def train_yolo(data_root, epochs=5, imgsz=640):
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")
    results = model.train(data=str(Path(data_root)/"data.yaml"),
                          epochs=epochs, imgsz=imgsz, batch=8,
                          project=str(ART/"vision"), name="yolo_demo")
    return Path(results.save_dir)/"weights"/"best.pt"

def quick_yolo_predict(best_weights, source_dir, conf=0.01, iou=0.45):
    from ultralytics import YOLO
    model = YOLO(str(best_weights))
    pred = model.predict(source=str(Path(source_dir)/"valid/images"), conf=conf, iou=iou, save=True,
                         project=str(ART/"vision"), name="predictions")
    scores = []
    for r in pred:
        if len(r.boxes) and hasattr(r.boxes, "conf"):
            scores.append(float(r.boxes.conf.max().cpu().item()))
        else:
            scores.append(0.0)
    return float(np.mean(scores)) if scores else 0.0

# -----------------------------------
# Unified inference helpers (INFER mode)
# -----------------------------------
DEFAULT_SEASON_WEIGHTS = get_default_seasonal_weights()
MONTH_NAME_TO_NUM = {
    "jan":1,"january":1,"feb":2,"february":2,"mar":3,"march":3,"apr":4,"april":4,
    "may":5,"jun":6,"june":6,"jul":7,"july":7,"aug":8,"august":8,"sep":9,"sept":9,"september":9,
    "oct":10,"october":10,"nov":11,"november":11,"dec":12,"december":12
}

def parse_season(s):
    if s is None: return None
    try:
        m = int(s)
        if 1 <= m <= 12: return m
    except Exception:
        pass
    return MONTH_NAME_TO_NUM.get(str(s).strip().lower(), None)

def robust_flow_baseline_from_training(train_csv, prefixes=("F_",)):
    df = pd.read_csv(train_csv, sep=None, engine="python", encoding_errors="ignore")
    # coerce numeric
    for c in df.columns:
        if c.lower() in ("timestamp","time","datetime","date","idx","index"): continue
        df[c] = pd.to_numeric(df[c], errors="coerce")
    feats = [c for c in df.columns if any(c.upper().startswith(p.upper()) for p in prefixes)]
    feats = [c for c in feats if df[c].notna().sum() > 0]
    if not feats:
        raise ValueError("No flow-like columns (F_*) found in training CSV.")
    mu = float(np.nanmean([df[c].mean() for c in feats]))
    stds = [df[c].std() for c in feats]
    std = float(np.nanmedian(stds))
    if not std or np.isnan(std):
        good = [s for s in stds if s and not np.isnan(s)]
        std = float(np.nanmean(good)) if len(good) else 1.0
    return mu, std, feats

def flow_anomaly_prob(flow_value, mu, std, p95_z=2.5):
    if not std or std <= 0: std = 1.0
    z = abs((flow_value - mu) / std)
    z01 = min(z / float(p95_z), 1.0)
    base = 1.0 / (1.0 + np.exp(-5.0 * (z01 - 0.5)))
    return float(base), float(z), float(z01)

def yolo_single_image_prob(weights_path, image_path, conf=0.05, iou=0.45):
    try:
        from ultralytics import YOLO
    except Exception:
        print("[Vision] ultralytics not installed; returning 0 vision score.")
        return 0.0, None
    model = YOLO(str(weights_path))
    results = model.predict(source=str(image_path), conf=conf, iou=iou, save=True, verbose=False)
    confs, save_dir = [], None
    for r in results:
        if hasattr(r, "save_dir"):
            save_dir = r.save_dir
        if hasattr(r, "boxes") and hasattr(r.boxes, "conf"):
            cs = r.boxes.conf
            if cs is not None and len(cs):
                confs.append(float(cs.max().cpu().item()))
    vis_score = float(np.mean(confs)) if len(confs) else 0.0
    return vis_score, save_dir

# -----------------------------------
# Main
# -----------------------------------
def main():
    args = parse_args()
    gpu_ok = (torch.cuda.is_available() and not args.force_cpu)
    device = torch.device("cuda" if gpu_ok else "cpu")
    print(f"[Info] Using device: {device}")

    # -------- INFER MODE (separate) --------
    if args.mode == "infer":
        if args.inference_flow is None:
            print("[ERROR] --inference_flow is required for --mode infer")
            sys.exit(1)

        # Season weight lookup
        season_w = get_default_seasonal_weights()
        if args.season_json and Path(args.season_json).exists():
            try:
                user_w = json.loads(Path(args.season_json).read_text())
                for k,v in user_w.items():
                    season_w[int(k)] = float(v)
            except Exception as e:
                print(f"[Season] Could not read season_json: {e}")
        month = parse_season(args.infer_season)
        w = float(season_w.get(month, 1.0)) if month else 1.0

        # Flow baseline from training CSV (F_*)
        try:
            mu, std, feats = robust_flow_baseline_from_training(args.batadal_train, prefixes=("F_",))
            print(f"[Flow] Baseline from training: mean≈{mu:.3f}, std≈{std:.3f} (from {len(feats)} flow sensors)")
        except Exception as e:
            print(f"[Flow] Could not derive baseline from training CSV: {e}")
            mu, std = 0.0, 1.0

        flow_prob, z, z01 = flow_anomaly_prob(args.inference_flow, mu, std, p95_z=2.5)

        # Vision probability (optional)
        vis_prob, savedir = 0.0, None
        if args.inference_image and args.inference_weights:
            if Path(args.inference_image).exists() and Path(args.inference_weights).exists():
                vis_prob, savedir = yolo_single_image_prob(args.inference_weights, args.inference_image, conf=0.05, iou=0.45)
                print(f"[Vision] Detection confidence → {vis_prob:.3f}")
            else:
                print("[Vision] Image/weights path not found; skipping vision scoring.")
        else:
            print("[Vision] No image/weights provided; skipping vision scoring.")

        # Fuse and seasonally adjust
        vw = float(np.clip(args.vision_weight, 0.0, 1.0))
        fw = 1.0 - vw
        base_prob = fw * flow_prob + vw * vis_prob
        final_prob = float(np.clip(base_prob * w, 0.0, 1.0))
        decision = "ANOMALY" if final_prob >= 0.6 else "NORMAL"

        # Prepare & save report
        Path(args.inference_out).parent.mkdir(parents=True, exist_ok=True)
        report = {
            "inputs": {
                "flow_value": args.inference_flow,
                "flow_baseline": {"mean": mu, "std": std},
                "flow_zscore": z,
                "flow_z_norm01": z01,
                "image": args.inference_image,
                "yolo_weights": args.inference_weights,
                "season_month": month,
                "season_weight": w,
                "vision_weight": vw
            },
            "scores": {
                "flow_prob": flow_prob,
                "vision_prob": vis_prob,
                "base_prob_fused": base_prob,
                "final_prob_season_adjusted": final_prob
            },
            "decision": decision,
            "artifacts": {
                "annotated_image_dir": str(savedir) if savedir else None
            }
        }
        Path(args.inference_out).write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        print(f"[OK] Saved unified inference report to {args.inference_out}")
        return

    # -------- TRAIN MODE (default) --------
    if not args.batadal_eval:
        print("[ERROR] --batadal_eval is required for --mode train")
        sys.exit(1)

    # Load & clean
    train_df, train_cols = load_csv_safely(args.batadal_train)
    eval_df,  eval_cols  = load_csv_safely(args.batadal_eval)

    # Strong alignment
    common_cols = align_common_features(
        train_df, eval_df, train_cols, eval_cols,
        feature_prefixes=args.feature_prefixes,
        feature_names=args.feature_names
    )
    if len(common_cols) == 0:
        common_cols = align_common_features(train_df, eval_df, train_cols, eval_cols)

    if len(common_cols) == 0:
        print("[ERROR] Could not find any common numeric sensor features.")
        print("Train sample columns:", [c for c in train_df.columns if c!='timestamp'][:20])
        print("Eval  sample columns:", [c for c in eval_df.columns  if c!='timestamp'][:20])
        print("Try adding --feature_prefixes \"L_T,F_,P_\" or explicit --feature_names.")
        sys.exit(1)

    # Restrict & interpolate
    train_df = train_df[["timestamp"] + common_cols].copy()
    eval_df  = eval_df[["timestamp"]  + common_cols].copy()
    train_df[common_cols] = train_df[common_cols].interpolate(limit_direction="both")
    eval_df[common_cols]  = eval_df[common_cols].interpolate(limit_direction="both")

    print(f"[SCADA] Using {len(common_cols)} aligned sensors: {common_cols[:6]}{'...' if len(common_cols)>6 else ''}")

    # Fit LSTM
    model, mu, sd = fit_lstm(train_df, common_cols, seq_len=args.seq_len,
                             epochs=args.epochs, batch_size=args.batch_size, device=device)

    # Forecast & anomaly
    scores_raw = forecast_and_anomaly(model, mu, sd, eval_df, common_cols,
                                      seq_len=args.seq_len, device=device)

    # Seasonal weights
    if args.season_mode == "csv":
        if not args.season_csv or not Path(args.season_csv).exists():
            raise FileNotFoundError("--season_mode csv requires --season_csv file")
        sw = get_seasonal_weights_csv(args.season_csv)
    elif args.season_mode == "auto":
        sw = infer_seasonal_weights_from_baseline(train_df, common_cols)
    else:
        sw = get_default_seasonal_weights()

    scores = apply_seasonal_adjustment(scores_raw, sw)

    # Save outputs
    scores.to_csv(ART/"scada_leak_scores.csv", index=False)
    topw = top_suspicious_windows(scores, window_h=6, topk=12)
    topw.to_csv(ART/"top_leak_windows.csv", index=False)
    save_plots(eval_df, common_cols, scores)
    print(f"[SCADA] Saved: {ART/'scada_leak_scores.csv'}, {ART/'top_leak_windows.csv'} and plots/*.png")

    # Optional YOLO pass
    if args.roboflow_zip:
        if ensure_ultralytics():
            ds_root = unzip_roboflow_zip(args.roboflow_zip, DATA/"vision")
            print(f"[Vision] Dataset at: {ds_root}")
            best = train_yolo(ds_root, epochs=args.yolo_epochs, imgsz=640)
            print(f"[Vision] Trained weights: {best}")
            try:
                vision_score = quick_yolo_predict(best, ds_root, conf=0.01, iou=0.45)
                print(f"[Vision] Mean detection confidence: {vision_score:.3f}")
            except Exception as e:
                print(f"[Vision] Prediction step skipped ({e})")
        else:
            print("[Vision] Skipping YOLO since ultralytics not installed.")

    print("\n[Done] Artifacts in ./artifacts\n"
          " - scada_leak_scores.csv (timestamp, anomaly_norm, season_weight, leak_prob)\n"
          " - top_leak_windows.csv (ranked suspicious intervals)\n"
          " - plots/flow_forecast_vs_actual.png (if features ≥1), plots/leak_probability.png\n")

if __name__ == "__main__":
    main()

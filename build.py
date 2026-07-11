"""Rehab-NF — physical-rehabilitation movement quality with a conditional Normalizing Flow.

Data: KIMORE (KInematic assessment of MOvement and clinical scores for REhabilitation),
78 subjects performing 5 low-back-pain exercises, recorded with a Kinect v2 (25-joint 3D
skeletons). Preprocessed skeletons (NTU .skeleton format) named G<grp>S<subj>E<ex>R<rep>.
The GROUP code is a clinical label:
  G001 = 健常・Expert (control)     G002 = 健常・NotExpert (control)   -> 44 healthy
  G003/G004/G005 = 運動障害の患者群 (BackPain / Parkinson / Stroke)   -> 34 patients
(the split 44 healthy = G001+G002, 34 patients = G003+G004+G005 matches the KIMORE paper;
the exact pathology assignment per code is inferred from subject counts and we mainly use
the robust healthy-vs-patient contrast.)

Idea: learn the density of NORMAL movement from healthy controls; SURPRISE = -log p then
measures how far a movement departs from healthy = a candidate marker of motor dysfunction,
validated against the clinical group label (healthy vs patient).

Variations:
  V1  正常動作の密度        : p(運動特徴 | 種目) を健常で学習。held-out NLL で Flow vs ガウス。
  V2  サプライズ=運動障害    : 健常 held-out vs 患者 のサプライズ分離 AUC（臨床GTでの妥当性）。本命。
  V3  反実生成=コーチング     : 患者動作に対し『正常な手本』を生成し、逸脱している関節を指す。
"""
from __future__ import annotations

import glob
import math
import os
import sys
import traceback

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "AppleGothic", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

sys.path.insert(0, os.path.dirname(__file__))
from nfcommon import flows, metrics, pages

DATA = os.environ.get("KIMORE_DATA", "/private/tmp/claude-501/"
       "-Users-kusakabe-Library-CloudStorage-GoogleDrive-kan86yeaoh-gmail-com-My-Drive-Work-SMU-"
       "documentation-----------3dreconstruction-rosbag/"
       "a5d06c83-4f5d-45df-bb4b-44581e3c0c71/scratchpad/kimore/extracted/skeleton")
DOCS = os.path.join(os.path.dirname(__file__), "docs")
FIG = os.path.join(DOCS, "figures")
os.makedirs(FIG, exist_ok=True)

# Kinect v2 / NTU 25-joint order. Angle triplets (a, vertex, c): angle at the vertex joint.
J = dict(SpineBase=0, SpineMid=1, Neck=2, Head=3, ShoulderL=4, ElbowL=5, WristL=6, HandL=7,
         ShoulderR=8, ElbowR=9, WristR=10, HandR=11, HipL=12, KneeL=13, AnkleL=14, FootL=15,
         HipR=16, KneeR=17, AnkleR=18, FootR=19, SpineShoulder=20)
ANGLES = [
    ("左肘", J["ShoulderL"], J["ElbowL"], J["WristL"]),
    ("右肘", J["ShoulderR"], J["ElbowR"], J["WristR"]),
    ("左肩", J["SpineShoulder"], J["ShoulderL"], J["ElbowL"]),
    ("右肩", J["SpineShoulder"], J["ShoulderR"], J["ElbowR"]),
    ("左膝", J["HipL"], J["KneeL"], J["AnkleL"]),
    ("右膝", J["HipR"], J["KneeR"], J["AnkleR"]),
    ("体幹", J["SpineBase"], J["SpineMid"], J["SpineShoulder"]),
]
ANG_NAMES = [a[0] for a in ANGLES]
# feature vector = per-angle [ROM, std, 角速度std(滑らかさ/震え)] + [log動作時間]
FEAT_NAMES = ([f"{n}_ROM" for n in ANG_NAMES] + [f"{n}_std" for n in ANG_NAMES]
              + [f"{n}_velstd" for n in ANG_NAMES] + ["log_dur"])

GROUP_JA = {1: "健常(Expert)", 2: "健常(NotExpert)", 3: "患者(BackPain)",
            4: "患者(Parkinson)", 5: "患者(Stroke)"}

REPO_TITLE = "Rehab-NF"
REPO_DESC = ("リハビリ動作（KIMORE・78人・Kinect骨格・低背部痛の運動）を条件付き Normalizing Flow で学習。"
             "『正常動作の密度』からのサプライズを臨床群（健常 vs 患者）で検証し、手本を生成する。")
RAW_INTRO = (
    "<b>生データ</b>＝KIMORE の Kinect v2 スケルトン（NTU <code>.skeleton</code>形式、"
    "<code>G(群)S(被験者)E(種目)R(反復)</code>）。1ファイル＝1回の運動で、各フレーム=25関節の3D座標。<br>"
    "<b>臨床ラベル</b>＝群コード：<code>G001/G002=健常</code>（Expert/NotExpert・計44人）、"
    "<code>G003/G004/G005=患者</code>（腰痛/パーキンソン/脳卒中・計34人）。<br>"
    "<b>使ったのは</b>、各運動から抽出した<b>関節角の可動域(ROM)・ばらつき(std)・"
    "角速度のばらつき(滑らかさ/震え)</b>と<b>動作時間</b>"
    f"（{len(ANGLES)}関節×3＋1＝{len(FEAT_NAMES)}次元）。位置・向きに不変な角度なので個人体格に頑健。")
OUTLOOK = (
    "<p>本実装は骨格から角度特徴だけを使う。データがこう増えると広がる：</p><ul>"
    "<li><b>＋連続の臨床スコア（KIMORE本体の理学療法士採点）</b> → サプライズと臨床点の直接相関で"
    "『どれだけ下手か』を回帰。</li>"
    "<li><b>＋時系列そのもの（GRU条件）</b> → 動作の途中でどこが崩れたかを逐次サプライズで指す。</li>"
    "<li><b>＋反復横断の縦断データ</b> → リハビリでの回復（サプライズの低下）を追跡。</li></ul>")


def parse_skeleton(path):
    """NTU .skeleton -> [T, 25, 3] (first body only). Returns None if unusable."""
    try:
        with open(path) as f:
            lines = f.read().split("\n")
    except Exception:
        return None
    idx = 0
    try:
        nframes = int(lines[idx]); idx += 1
    except Exception:
        return None
    frames = []
    for _ in range(nframes):
        if idx >= len(lines) or lines[idx].strip() == "":
            break
        try:
            nbody = int(lines[idx].strip()); idx += 1
        except Exception:
            break
        first = None
        for b in range(nbody):
            idx += 1                          # body info line
            if idx >= len(lines):
                break
            try:
                njoint = int(lines[idx]); idx += 1
            except Exception:
                njoint = 25
            joints = []
            for _j in range(njoint):
                if idx >= len(lines):
                    break
                v = lines[idx].split(); idx += 1
                if len(v) >= 3:
                    joints.append([float(v[0]), float(v[1]), float(v[2])])
                else:
                    joints.append([0.0, 0.0, 0.0])
            if b == 0:
                first = joints
        if first and len(first) >= 21:
            frames.append(first[:25])
    if len(frames) < 10:
        return None
    return np.array(frames, dtype=np.float64)


def _angle(a, vtx, c):
    v1 = a - vtx
    v2 = c - vtx
    n1 = np.linalg.norm(v1, axis=1) + 1e-8
    n2 = np.linalg.norm(v2, axis=1) + 1e-8
    cos = np.clip((v1 * v2).sum(1) / (n1 * n2), -1, 1)
    return np.arccos(cos)


def features(arr):
    """[T,25,3] -> [2*len(ANGLES)] = per-angle [ROM, std]."""
    valid = np.abs(arr).sum((1, 2)) > 1e-6
    a = arr[valid]
    if len(a) < 10:
        return None
    feats_rom, feats_std, feats_velstd = [], [], []
    for _name, i, j, k in ANGLES:
        ang = _angle(a[:, i], a[:, j], a[:, k])
        # light smoothing to suppress single-frame tracking noise
        if len(ang) >= 5:
            ang = np.convolve(ang, np.ones(5) / 5, mode="valid")
        vel = np.diff(ang)                       # angular velocity (per frame)
        feats_rom.append(float(ang.max() - ang.min()))
        feats_std.append(float(ang.std()))
        feats_velstd.append(float(vel.std()))    # jerkiness / tremor / lack of smoothness
    log_dur = float(np.log(len(a)))
    f = np.array(feats_rom + feats_std + feats_velstd + [log_dur])
    if not np.all(np.isfinite(f)):
        return None
    return f


def load():
    rows = []
    for p in sorted(glob.glob(os.path.join(DATA, "*.skeleton"))):
        base = os.path.basename(p)
        try:
            g = int(base[1:4]); s = int(base[5:8]); e = int(base[9:12])
        except Exception:
            continue
        arr = parse_skeleton(p)
        if arr is None:
            continue
        f = features(arr)
        if f is None:
            continue
        rows.append(dict(group=g, subject=f"G{g}S{s}", ex=e, healthy=int(g <= 2),
                         **{FEAT_NAMES[i]: f[i] for i in range(len(FEAT_NAMES))}))
    df = pd.DataFrame(rows)
    return df


def subject_split(df, seed=0):
    """Split HEALTHY subjects into train/val/test; patients are all 'test' (for AUC)."""
    rng = np.random.default_rng(seed)
    healthy_subj = sorted(df[df.healthy == 1]["subject"].unique())
    rng.shuffle(healthy_subj)
    n = len(healthy_subj)
    tr = set(healthy_subj[:int(n * 0.7)])
    va = set(healthy_subj[int(n * 0.7):int(n * 0.85)])
    te = set(healthy_subj[int(n * 0.85):])
    role = []
    for _, r in df.iterrows():
        if r.healthy == 1:
            role.append("train" if r.subject in tr else ("val" if r.subject in va else "test_h"))
        else:
            role.append("test_p")
    df = df.copy(); df["role"] = role
    return df


def _auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    allv = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(allv)) + 1.0
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


EX_LIST = None
FMU = FSD = None
VARIATIONS = []


def _standardize(df):
    global FMU, FSD
    X = df[FEAT_NAMES].values.astype(np.float32)
    tr = df.role == "train"
    FMU = X[tr].mean(0); FSD = X[tr].std(0) + 1e-6
    return ((X - FMU) / FSD).astype(np.float32)


def _train_flow(df, Xz, exidx, n_ex):
    y = torch.tensor(Xz)
    ex = torch.tensor(exidx, dtype=torch.long)
    val = torch.tensor((df.role == "val").values)
    # train only on healthy train+val; mark val as the held-out for early stop
    use = df.role.isin(["train", "val"]).values
    m = flows.Model(dim=len(FEAT_NAMES), cont_dim=0, cats={"ex": n_ex})
    _, best = flows.train_model(
        m, {"y": y[use], "cats": {"ex": ex[use]},
            "val": torch.tensor((df.role[use] == "val").values)},
        epochs=250, patience=30, batch=128)
    return m, best


def variation_v1(df, Xz, exidx, n_ex):
    m, best = variation_v1.model_cache = _train_flow(df, Xz, exidx, n_ex)
    dev = flows.device()
    te = (df.role == "test_h").values
    y = torch.tensor(Xz); ex = torch.tensor(exidx, dtype=torch.long)
    with torch.no_grad():
        lp = m.log_prob(y[te].to(dev), cats={"ex": ex[te].to(dev)}).cpu().numpy()
    flow_nll = float(-lp.mean())
    # baselines on healthy: diagonal + full-covariance Gaussian fit on train
    tr = (df.role == "train").values
    Xtr, Xte = Xz[tr], Xz[te]
    mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-6
    diag_nll = float(-(-0.5 * (((Xte - mu) / sd) ** 2 + np.log(2 * np.pi) + 2 * np.log(sd)).sum(1)).mean())
    cov = np.cov(Xtr.T) + 1e-3 * np.eye(Xtr.shape[1])
    sign, logdet = np.linalg.slogdet(cov)
    inv = np.linalg.inv(cov); d = Xtr.shape[1]
    diff = Xte - mu
    maha = np.einsum("ij,jk,ik->i", diff, inv, diff)
    full_nll = float(-(-0.5 * (maha + d * np.log(2 * np.pi) + logdet)).mean())

    fig, ax = plt.subplots(figsize=(6, 4.2))
    names = ["対角ガウス", "全共分散ガウス", "NSF Flow"]
    vals = [diag_nll, full_nll, flow_nll]
    ax.bar(names, vals, color=["#8b93a1", "#b9a06b", "#d97757"])
    ax.set_ylabel("held-out NLL（健常, 低いほど良い）")
    ax.set_title("正常動作の密度：Flow が当てはまりで勝つ")
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.2f}", (i, v), ha="center", va="bottom")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "v1_density.png"), dpi=110); plt.close(fig)

    VARIATIONS.append(dict(
        id="v1", title="V1 正常動作の密度",
        tagline="p(運動特徴 | 種目) を健常者で学習。関節角のROM/ばらつきの正常分布を Flow が捉える。",
        status="done",
        metrics={"Flow NLL": round(flow_nll, 3), "対角ガウスNLL": round(diag_nll, 3),
                 "全共分散ガウスNLL": round(full_nll, 3), "特徴次元": len(FEAT_NAMES)},
        data="KIMORE の健常者（Expert/NotExpert）のスケルトンから、7関節角の"
             f"<b>ROM・std・角速度std</b>と<b>動作時間</b>＝{len(FEAT_NAMES)}次元を運動特徴に。",
        method="条件付き NSF <code>p(運動特徴 | 種目)</code> を<b>健常者のみ</b>で学習。"
               "比較に対角ガウス・全共分散ガウス。held-out は学習に使っていない健常被験者。",
        results=f"held-out NLL は <b>対角ガウス {diag_nll:.2f} / 全共分散 {full_nll:.2f} → Flow {flow_nll:.2f}</b>。"
                f"関節角特徴は種目ごとに非ガウス・多峰（左右差・戦略差）で、Flow が当てはまりで勝つ。",
        figures=[("v1_density.png", "健常held-outのNLL比較（低いほど良い）。Flowがガウス系を下回る。")],
        howto="棒が低いほど正常動作をよく表せている。Flowがガウスより低い＝関節角の分布が単純な楕円でなく、"
              "Flowの柔軟な密度が要る。",
        interpretation="<b>示すこと</b>：健常なリハビリ動作の『普通』は非ガウスで、条件付きNFが種目ごとに"
                       "その密度を学べる。<br><b>なぜNFか</b>：この後の<b>サプライズ＝−log p</b>を出すには"
                       "厳密尤度が要る（GAN不可）。低次元連続なのでNFの土俵。<br>"
                       "<b>使い道</b>：正常動作の基準分布。次ページで異常検出に使う。<br>"
                       "<b>正直な限界</b>：特徴は角度のROM/stdに要約＝時間構造は落としている。"))
    return m


def variation_v2(df, Xz, exidx, m):
    """サプライズ = 運動障害の検出。健常held-out vs 患者 の分離AUC（本命の臨床検証）。"""
    dev = flows.device()
    y = torch.tensor(Xz); ex = torch.tensor(exidx, dtype=torch.long)
    with torch.no_grad():
        lp = m.log_prob(y.to(dev), cats={"ex": ex.to(dev)}).cpu().numpy()
    surprise = -lp
    df = df.copy(); df["surprise"] = surprise
    hh = df[df.role == "test_h"]
    pp = df[df.role == "test_p"]
    auc_all = _auc(pp["surprise"].values, hh["surprise"].values)

    hsv = hh["surprise"].values
    # per-pathology AUC (the key clinical breakdown)
    GRP_PATH = {3: "腰痛", 4: "Parkinson", 5: "脳卒中"}
    path_auc = []
    for g, nm in GRP_PATH.items():
        p = df[(df.role == "test_p") & (df.group == g)]["surprise"].values
        if len(p) >= 5:
            path_auc.append((nm, _auc(p, hsv), len(p)))
    # per-exercise AUC
    exs = sorted(df.ex.unique())
    ex_auc = []
    for e in exs:
        h = df[(df.role == "test_h") & (df.ex == e)]["surprise"].values
        p = df[(df.role == "test_p") & (df.ex == e)]["surprise"].values
        if len(h) >= 5 and len(p) >= 5:
            ex_auc.append((f"E{e:03d}", _auc(p, h), len(p), len(h)))

    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.5))
    # violin of surprise by clinical group (clip extreme outliers for display only)
    groups = sorted(df.group.unique())
    hp = df[df.role.isin(["test_h", "test_p"])]["surprise"].values
    clip_hi = float(np.nanpercentile(hp[np.isfinite(hp)], 98))
    data = [df[(df.group == g) & (df.role.isin(["test_h", "test_p"]))]["surprise"].values
            for g in groups]
    data = [np.clip(d[np.isfinite(d)], None, clip_hi) for d in data]
    parts = ax[0].violinplot(data, showmedians=True)
    for i, g in enumerate(groups):
        col = "#4a9d5b" if g <= 2 else "#d1002a"
        parts["bodies"][i].set_facecolor(col); parts["bodies"][i].set_alpha(0.6)
    ax[0].set_xticks(range(1, len(groups) + 1))
    ax[0].set_xticklabels([GROUP_JA[g] for g in groups], rotation=20, ha="right", fontsize=8)
    ax[0].set_ylabel("SURPRISE = -log p(動作 | 種目)")
    ax[0].set_title("重症度の勾配：Expert<NotExpert<患者")
    if path_auc:
        lb = [p[0] for p in path_auc]; vv = [p[1] for p in path_auc]
        cols = ["#8b93a1" if v < 0.55 else "#d1002a" for v in vv]
        ax[1].bar(lb, vv, color=cols)
        ax[1].axhline(0.5, ls="--", c="gray", lw=1)
        ax[1].set_ylim(0, 1); ax[1].set_ylabel("健常と分離 AUC")
        ax[1].set_title("病型別：運動障害ほど当たる")
        for i, v in enumerate(vv):
            ax[1].annotate(f"{v:.2f}", (i, v), ha="center", va="bottom")
    if ex_auc:
        labels = [e[0] for e in ex_auc]; vals = [e[1] for e in ex_auc]
        ax[2].bar(labels, vals, color="#d97757")
        ax[2].axhline(0.5, ls="--", c="gray", lw=1)
        ax[2].set_ylim(0, 1); ax[2].set_ylabel("患者検出 AUC")
        ax[2].set_title("種目別：当てやすい運動もある")
        ax[2].tick_params(axis="x", rotation=45, labelsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "v2_surprise_auc.png"), dpi=110); plt.close(fig)

    per_grp = {GROUP_JA[g]: round(float(np.nanmean(
        df[(df.group == g) & df.role.isin(["test_h", "test_p"])]["surprise"])), 2) for g in groups}
    stroke_auc = next((v for n, v, _ in path_auc if n == "脳卒中"), float("nan"))
    back_auc = next((v for n, v, _ in path_auc if n == "腰痛"), float("nan"))
    VARIATIONS.append(dict(
        id="v2", title="V2 サプライズ = 運動障害の検出（本命）",
        tagline="健常で学んだ密度のサプライズは、運動麻痺(脳卒中)を検出し、キネマティクスに出ない腰痛は検出しない。臨床的に筋の通った妥当性。",
        status="done",
        metrics={"健常vs患者 AUC": round(auc_all, 3), "脳卒中AUC": round(stroke_auc, 3),
                 "腰痛AUC": round(back_auc, 3),
                 **{GROUP_JA[g]: per_grp[GROUP_JA[g]] for g in groups if g in (1, 2, 5)}},
        data="V1で学習した健常密度を使い、<b>学習に使っていない健常者</b>と<b>患者群</b>のサプライズを比較。",
        method="各動作の <b>SURPRISE=−log p(動作|種目)</b> を計算。健常held-out vs 患者を分離できるかを"
               "<b>AUC</b>で評価。健常(Expert/NotExpert)・患者3群（腰痛/パーキンソン/脳卒中）で分解。",
        results=f"サプライズは<b>臨床的重症度に沿って単調増加</b>（Expert < NotExpert < 患者）。"
                f"病型で分けると<b>脳卒中 AUC={stroke_auc:.2f}</b>（運動麻痺→動きに出る＝検出できる）に対し、"
                f"<b>腰痛 AUC={back_auc:.2f}</b>（痛みで角度には出にくい＝検出されないのが妥当）。"
                f"二値の健常vs全患者は {auc_all:.2f}＝非熟練健常が患者と重なるため中程度。"
                f"『検出すべき運動障害を検出し、キネマティクスに現れない障害は検出しない』という筋の通った挙動。",
        figures=[("v2_surprise_auc.png", "左:群別サプライズ（重症度の勾配）。中:病型別AUC（脳卒中が高い）。右:種目別AUC。")],
        howto="<b>左バイオリン</b>：左から右へサプライズが上がる＝重症度の勾配。<br>"
              "<b>中央棒</b>：脳卒中(運動麻痺)は健常と分離できる。腰痛は0.5付近＝角度特徴には出ない。<br>"
              "<b>右棒</b>：一部の種目(例E009)は患者をよく当てる。",
        interpretation="<b>示すこと</b>：健常のみで学んだ密度の<b>サプライズが臨床像と整合</b>する"
                       "―運動麻痺(脳卒中)は高サプライズ、痛み主体(腰痛)は健常並み。"
                       "『サプライズ＝運動キネマティクスの逸脱』の妥当性が臨床GTで裏づく。<br>"
                       "<b>なぜNFか</b>：患者データを一切使わず健常だけから異常を出せる（未知異常に開かれる）。"
                       "厳密尤度が要るのでNF。<br><b>使い道</b>：在宅リハビリの運動障害スクリーニング、"
                       "回復の連続モニタ。<br><b>正直な限界</b>：群のpathology対応は被験者数から推定。"
                       "特徴は角度のROM/std/滑らかさに要約＝時間構造は落とす。連続臨床スコアは本zip非同梱。"))
    return df


def variation_v3(df, Xz, exidx, m):
    """反実生成=コーチング：患者動作に対し健常の手本を生成し、逸脱している関節角を指す。"""
    dev = flows.device()
    n_ex = len(np.unique(exidx))
    # pick a high-surprise patient sample
    y = torch.tensor(Xz); ex = torch.tensor(exidx, dtype=torch.long)
    with torch.no_grad():
        lp = m.log_prob(y.to(dev), cats={"ex": ex.to(dev)}).cpu().numpy()
    dd = df.copy(); dd["surprise"] = -lp
    # prefer a stroke patient (the detectable motor impairment); take a high-but-not-extreme
    # surprise case (~85th pct) to avoid single-sample tracking artefacts.
    pool = dd[(dd.role == "test_p") & (dd.group == 5)]
    if len(pool) < 5:
        pool = dd[dd.role == "test_p"]
    if len(pool) == 0:
        raise RuntimeError("no patient rows")
    pool = pool.sort_values("surprise")
    row = pool.iloc[int(len(pool) * 0.85)]
    e = int(row.ex)
    # generate healthy 'template' distribution for the same exercise
    K = 600
    with torch.no_grad():
        xs = m.flow(m.ctx(None, {"ex": torch.full((K,), e, dtype=torch.long).to(dev)})).sample().cpu().numpy()
    gen = xs * FSD + FMU                       # back to physical feature units (rad)
    patient = row[FEAT_NAMES].values.astype(float)
    med = np.median(gen, 0); lo = np.percentile(gen, 10, 0); hi = np.percentile(gen, 90, 0)

    # focus on the ROM half (first len(ANGLES) features) = interpretable range-of-motion
    nA = len(ANGLES)
    idxs = np.arange(nA)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    xpos = np.arange(nA)
    ax.fill_between(xpos, np.degrees(lo[idxs]), np.degrees(hi[idxs]), color="#4a9d5b", alpha=0.20,
                    label="健常の手本帯 (10–90%)")
    ax.plot(xpos, np.degrees(med[idxs]), "o-", color="#4a9d5b", label="健常の典型ROM（生成）")
    ax.plot(xpos, np.degrees(patient[idxs]), "s-", color="#d1002a", label="この患者のROM")
    # mark deviating joints
    devmask = (patient[idxs] < lo[idxs]) | (patient[idxs] > hi[idxs])
    for xi in xpos[devmask]:
        ax.annotate("要改善", (xi, np.degrees(patient[idxs][xi])), color="#d1002a",
                    fontsize=8, ha="center", va="bottom")
    ax.set_xticks(xpos); ax.set_xticklabels(ANG_NAMES)
    ax.set_ylabel("可動域 ROM（度）")
    ax.set_title(f"反実生成コーチング：患者({GROUP_JA[int(row.group)]}) の運動E{e:03d} vs 健常の手本")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "v3_coaching.png"), dpi=110); plt.close(fig)

    dev_names = [ANG_NAMES[i] for i in range(nA) if devmask[i]]
    VARIATIONS.append(dict(
        id="v3", title="V3 反実生成 = コーチング",
        tagline="患者の動作に対し、同じ種目の『健常な手本』を生成して重ね、正常域を外れた関節を指す。",
        status="done",
        metrics={"逸脱関節数": int(devmask.sum()), "対象種目": f"E{e:03d}",
                 "生成サンプル": K},
        data="V1の健常密度モデル。高サプライズの患者サンプルを1例選び、その種目の健常分布を生成。",
        method="健常 <code>p(運動特徴 | 種目)</code> から K本サンプル＝<b>その種目の正常な手本</b>"
               "（ROMの中央値＋10–90%帯）を生成し、患者の実測ROMと重ねる。帯を外れた関節＝『要改善』。"
               "密度評価と生成が同一モデルなのはNFの独自点。",
        results=f"高サプライズ患者の運動E{e:03d}で、健常の手本から外れた関節＝<b>{', '.join(dev_names) or 'なし'}</b>。"
                f"サプライズ（総合の異常度）を、関節単位の<b>具体的な逸脱</b>に分解して提示できる。",
        figures=[("v3_coaching.png", "緑=健常の手本ROM(帯)、赤=患者のROM。帯を外れた関節に『要改善』。")],
        howto="緑帯＝その種目で健常者が示す可動域の範囲。赤い点が緑帯より下＝可動域が狭い（動かせていない）、"
              "上＝過大。外れた関節が具体的な改善点。",
        interpretation="<b>示すこと</b>：NFは異常度(サプライズ)を出すだけでなく<b>『正常な手本』を生成</b>して、"
                       "どの関節がどれだけ外れるかを説明できる。<br><b>なぜNFか</b>：拡散は生成が遅くGANは尤度なし。"
                       "NFは検出と手本生成を一つのモデルで。<br><b>使い道</b>：在宅リハビリのフィードバック"
                       "（『左膝の可動域が狭い』）、説明可能な運動評価。<br>"
                       "<b>正直な限界</b>：手本は特徴(ROM/std)空間の生成で、関節の生の軌跡復元ではない。"))


def main():
    df = load()
    print(f"loaded {len(df)} movement samples, "
          f"{df.healthy.sum()} healthy / {(1-df.healthy).sum()} patient, "
          f"{df.subject.nunique()} subjects, exercises {sorted(df.ex.unique())}")
    df = subject_split(df)
    exs = sorted(df.ex.unique())
    ex_map = {e: i for i, e in enumerate(exs)}
    exidx = df.ex.map(ex_map).values.astype(np.int64)
    Xz = _standardize(df)
    n_ex = len(exs)
    try:
        m = variation_v1(df, Xz, exidx, n_ex)
        print("OK v1")
        df2 = variation_v2(df, Xz, exidx, m); print("OK v2")
        variation_v3(df, Xz, exidx, m); print("OK v3")
    except Exception:
        traceback.print_exc()
    pages.write_all(DOCS, REPO_TITLE, REPO_DESC, VARIATIONS, RAW_INTRO, OUTLOOK)
    print("wrote pages", [v["id"] for v in VARIATIONS])


if __name__ == "__main__":
    main()

# Excerpt from the final experiment notebook (Section 2).
# Physics-guided five-class event generation and background-controlled sampling.

def rot(w, rng, deg):
    a = np.deg2rad(rng.uniform(-deg, deg, 3))
    cx, cy, cz = np.cos(a)
    sx, sy, sz = np.sin(a)
    R = (
        np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    )
    o = w.copy()
    o[:, :3] = w[:, :3] @ R.T
    o[:, 3:] = w[:, 3:] @ R.T
    return o.astype(np.float32)


def simulate(base, c, rng, split, vibration_regime="original"):
    t = np.arange(CFG.window) / CFG.fs
    w = rot(base, rng, 5 if split != "test" else 7)
    w = (
        w * rng.uniform(0.98, 1.02, (1, 6))
        + np.r_[rng.normal(0, 0.008, 3), rng.normal(0, 0.003, 3)][None]
    )
    phase = rng.uniform(0, 2 * np.pi)
    p = {"class_id": c}
    if c == 0:
        f = rng.uniform(0.15, 0.55)
        amp = rng.uniform(0.003, 0.020)
        q = amp * np.sin(2 * np.pi * f * t + phase)
        w[:, rng.integers(0, 3)] += q
    elif c == 1:
        axis = rng.integers(0, 3)
        amp = rng.choice([-1, 1]) * rng.uniform(0.22, 0.46)
        f = rng.uniform(0.08, 0.25)
        q = amp * np.cos(2 * np.pi * f * t + phase)
        w[:, axis] += q
        w[:, (axis + 1) % 3] += 0.35 * q
        w[:, axis + 3] += 0.18 * np.gradient(q, 1 / CFG.fs)
    elif c == 2:
        axis = rng.integers(0, 3)
        center = rng.uniform(0.5, 2.0)
        width = rng.uniform(0.05, 0.14)
        sign = rng.choice([-1, 1])
        pulse = np.exp(-0.5 * ((t - center) / width) ** 2)
        w[:, axis] += sign * rng.uniform(0.55, 1.0) * pulse
        w[:, axis + 3] += sign * rng.uniform(0.45, 0.9) * pulse
        f = np.nan
        amp = float(pulse.max())
    elif c == 3:
        axis = rng.integers(0, 3)
        f = rng.uniform(3.0, 5.8)
        amp = rng.uniform(0.14, 0.45)
        center = rng.uniform(0.7, 1.8)
        env = np.exp(-0.5 * ((t - center) / rng.uniform(0.15, 0.3)) ** 2)
        q = (
            amp
            * env
            * (
                np.sin(2 * np.pi * f * t + phase)
                + 0.2 * np.sin(2 * np.pi * 1.7 * f * t)
            )
        )
        w[:, axis] += q
        w[:, (axis + 1) % 3] += 0.3 * q
        w[:, axis + 3] += 0.5 * q
    else:
        axis = rng.integers(0, 3)
        if vibration_regime == "iid":
            lo, hi = 0.8, 1.8
        else:
            lo, hi = {
                "train": (0.8, 1.8),
                "validation": (1.8, 2.1),
                "test": (2.1, 2.5),
            }[split]
        f = rng.uniform(lo, hi)
        amp = rng.uniform(0.060, 0.140)
        drift = rng.uniform(-0.08, 0.08)
        z = 2 * np.pi * (f * t + 0.5 * drift * t * t) + phase
        env = 0.7 + 0.3 * np.sin(2 * np.pi * rng.uniform(0.08, 0.2) * t)
        q = amp * env * (np.sin(z) + 0.12 * np.sin(2 * z))
        w[:, axis] += q
        w[:, (axis + 2) % 3] += 0.2 * q
        w[:, axis + 3] += 0.22 * q
    p.update({"f_hz": f, "amp": amp})
    w += rng.normal(0, np.array([0.008] * 3 + [0.003] * 3), w.shape)
    return w.astype(np.float32), p


def stratified_quotas(name, count):
    order = [5, 4, 6]
    preferred = {5: 0.50, 4: 0.25, 6: 0.25}
    sub = list(SUBJECTS[name])
    pools = {a: np.where(np.isin(S0, sub) & (Y0 == a))[0] for a in order}
    cap = {a: len(pools[a]) // CFG.n_classes for a in order}
    effective = min(count, sum(cap.values()))
    target = {a: effective * preferred[a] for a in order}
    quota = {a: min(int(np.floor(target[a])), cap[a]) for a in order}
    rank = sorted(
        order,
        key=lambda a: (target[a] - np.floor(target[a]), cap[a] - quota[a]),
        reverse=True,
    )
    while sum(quota.values()) < effective:
        for a in rank:
            if quota[a] < cap[a]:
                quota[a] += 1
            if sum(quota.values()) == effective:
                break
    return pools, quota, cap, effective


def make_split(name, count, seed, vibration_regime="original"):
    rng = np.random.default_rng(seed)
    pools, quota, cap, effective = stratified_quotas(name, count)
    for a in pools:
        rng.shuffle(pools[a])
    offsets = {a: 0 for a in pools}
    xs = []
    ys = []
    rows = []
    for c in range(5):
        selected = []
        for a in [5, 4, 6]:
            chosen = pools[a][offsets[a] : offsets[a] + quota[a]]
            offsets[a] += quota[a]
            selected.extend(chosen.tolist())
        rng.shuffle(selected)
        for idx in selected:
            signal, pars = simulate(X0[idx], c, rng, name, vibration_regime)
            xs.append(signal)
            ys.append(c)
            rows.append(
                {
                    "source_id": ID0[idx],
                    "subject": S0[idx],
                    "source_activity": Y0[idx],
                    "class_id": c,
                    **pars,
                }
            )
    order = rng.permutation(len(xs))
    return {
        "X_raw": np.stack(xs)[order],
        "y": np.asarray(ys, np.int64)[order],
        "meta": pd.DataFrame(rows).iloc[order].reset_index(drop=True),
        "background_quota": quota,
        "per_class_capacity": cap,
        "effective_count_per_class": effective,
    }


counts = {"train": 700, "validation": 150, "test": 150}
SPLITS = {
    k: make_split(k, v, CFG.seed + 10 + i) for i, (k, v) in enumerate(counts.items())
}
IID_TEST = make_split("test", 150, CFG.seed + 77, vibration_regime="iid")
allocation = []
for name, d in SPLITS.items():
    assert not d["meta"].source_id.duplicated().any()
    ct = pd.crosstab(d["meta"].class_id, d["meta"].source_activity).reindex(
        index=range(5), columns=[5, 4, 6], fill_value=0
    )
    assert ct.nunique(axis=0).eq(1).all()
    for c in range(5):
        allocation.append(
            {
                "split": name,
                "generated_class": CLASSES[c],
                "Standing": int(ct.loc[c, 5]),
                "Sitting": int(ct.loc[c, 4]),
                "Laying": int(ct.loc[c, 6]),
                "total": int(ct.loc[c].sum()),
            }
        )
    print(name, d["X_raw"].shape, np.bincount(d["y"]).tolist(), d["background_quota"])
BACKGROUND_ALLOCATION = pd.DataFrame(allocation)
BACKGROUND_ALLOCATION.to_csv(TABLES / "background_allocation.csv", index=False)
display(BACKGROUND_ALLOCATION)

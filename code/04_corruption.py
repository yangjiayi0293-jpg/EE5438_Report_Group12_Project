# Excerpt from the final experiment notebook (Section 3).
# Signal standardization, sensor-corruption definitions and SNR measurement.

SCALER = StandardScaler().fit(SPLITS["train"]["X_raw"].reshape(-1, 6))


def scale(x):
    return SCALER.transform(x.reshape(-1, 6)).reshape(x.shape).astype(np.float32)


for d in SPLITS.values():
    d["X"] = scale(d["X_raw"])
IID_TEST["X"] = scale(IID_TEST["X_raw"])
joblib.dump(SCALER, MODELS / "scaler.joblib")


def corrupt_raw(x, kind, seed):
    rng = np.random.default_rng(seed)
    o = x.copy().astype(np.float32)
    t = np.linspace(-1, 1, CFG.window)[None, :, None]
    if kind == "clean":
        return o
    if kind.startswith("gaussian_"):
        f = {"gaussian_low": 1, "gaussian_medium": 2, "gaussian_high": 3}[kind]
        sig = np.array([0.012] * 3 + [0.005] * 3) * f
        o += rng.normal(0, sig, o.shape)
    elif kind == "bias_drift":
        o += rng.normal(
            0, np.array([0.02] * 3 + [0.008] * 3), (len(o), 1, 6)
        ) + t * rng.normal(0, np.array([0.03] * 3 + [0.012] * 3), (len(o), 1, 6))
    elif kind == "axis_rotation":
        for i in range(len(o)):
            o[i] = rot(o[i], rng, 12)
    elif kind == "sample_dropout":
        for i in range(len(o)):
            for j in np.where(rng.random(CFG.window) < 0.05)[0]:
                o[i, j] = o[i, max(j - 1, 0)]
    elif kind == "combined":
        o = corrupt_raw(o, "gaussian_medium", seed + 1)
        o = corrupt_raw(o, "bias_drift", seed + 2)
        o = corrupt_raw(o, "sample_dropout", seed + 3)
    else:
        raise KeyError(kind)
    return o.astype(np.float32)


CONDITIONS = [
    "clean",
    "gaussian_low",
    "gaussian_medium",
    "gaussian_high",
    "bias_drift",
    "axis_rotation",
    "sample_dropout",
    "combined",
]
TEST_RAW = {
    c: corrupt_raw(SPLITS["test"]["X_raw"], c, CFG.seed + 100 + i)
    for i, c in enumerate(CONDITIONS)
}
TEST = {c: scale(v) for c, v in TEST_RAW.items()}


def snr(a, b):
    return (
        np.inf
        if np.allclose(a, b)
        else 10 * np.log10((np.mean(a * a) + 1e-12) / (np.mean((b - a) ** 2) + 1e-12))
    )


SNR = pd.DataFrame(
    {
        "condition": CONDITIONS,
        "snr_db": [snr(TEST_RAW["clean"], TEST_RAW[c]) for c in CONDITIONS],
    }
)
display(SNR)

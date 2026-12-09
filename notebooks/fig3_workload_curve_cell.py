# Step 13b: Workload curve (own figure): patients flagged vs readmissions caught per 1,000 discharges
WL_MODELS = ["Logistic regression", "LightGBM", "MLP (embeddings)"]
n_te, n_pos = len(yt), int(yt.sum())
fig, ax = plt.subplots(figsize=(3.5, 3.0))   # one IEEE column wide
wl_rows = []
for name in WL_MODELS:
    p = cal_test[name]
    cuts = np.sort(np.unique(p))[::-1]       # every distinct calibrated risk level, high to low
    flagged = np.array([(p >= t).sum() for t in cuts]) * 1000 / n_te
    caught = np.array([((p >= t) & (yt == 1)).sum() for t in cuts]) * 1000 / n_te
    flagged, caught = np.r_[0, flagged], np.r_[0, caught]
    line, = ax.step(flagged, caught, where="post", lw=1.4, label=name)
    t0 = thresholds[name]["sens70"]           # frozen operating point from the validation set
    f0 = (p >= t0).sum() * 1000 / n_te
    c0 = ((p >= t0) & (yt == 1)).sum() * 1000 / n_te
    ax.plot(f0, c0, "o", color=line.get_color(), ms=5, mec="k", mew=0.6)
    for t, f, c in zip(np.r_[np.inf, cuts], flagged, caught):
        wl_rows.append(dict(model=name, threshold=t, flagged_per_1000=f, caught_per_1000=c,
                            sensitivity=c / (n_pos * 1000 / n_te) if n_pos else np.nan))
xs = np.array([0, 1000])
ax.plot(xs, xs * n_pos / n_te, "k--", lw=0.9, label="Random flagging")
ax.plot([0, n_pos * 1000 / n_te, 1000], [0, n_pos * 1000 / n_te, n_pos * 1000 / n_te], ":", color="grey", lw=0.9,
        label="Perfect model")
ax.axhline(0.70 * n_pos * 1000 / n_te, color="grey", lw=0.6, alpha=0.6)
ax.text(990, 0.70 * n_pos * 1000 / n_te - 1, "70% caught", ha="right", va="top", fontsize=7, color="grey")
ax.set(xlim=(0, 1000), ylim=(0, n_pos * 1000 / n_te * 1.05),
       xlabel="Patients flagged per 1,000 discharges", ylabel="Readmissions caught per 1,000")
ax.legend(fontsize=7, loc="lower right", frameon=False)
ax.tick_params(labelsize=7); ax.xaxis.label.set_size(8); ax.yaxis.label.set_size(8)
plt.tight_layout()
plt.savefig(RESULTS / "workload_curve.png", dpi=300)
plt.show()
workload = pd.DataFrame(wl_rows)
workload.to_csv(RESULTS / "workload_curve.csv", index=False)

# Numbers for the text: extra alerts and catches when moving from 70% to 80% sensitivity (test set, LightGBM)
w = workload[workload.model == "LightGBM"]
for target in (0.70, 0.80):
    r = w[w.sensitivity >= target].iloc[0]
    print(f"LightGBM, first point with sensitivity >= {target:.0%}: "
          f"{r.flagged_per_1000:.0f} flagged, {r.caught_per_1000:.0f} caught per 1,000 discharges")

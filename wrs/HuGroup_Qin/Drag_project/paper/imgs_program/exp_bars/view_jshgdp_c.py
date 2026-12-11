import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from pathlib import Path
from matplotlib import font_manager
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

for name in (
    "Times_New_Roman.ttf", "Times_New_Roman_Bold.ttf",
    "Times_New_Roman_Italic.ttf", "Times_New_Roman_Bold_Italic.ttf",
):
    p = Path("/usr/share/fonts/truetype/msttcorefonts") / name
    if p.is_file():
        font_manager.fontManager.addfont(str(p))

z = np.load(Path(__file__).resolve().parent / "_jshgdp_c.npz", allow_pickle=True)
TICK_FS, LABEL_FS, CBAR_FS = float(z["TICK_FS"]), float(z["LABEL_FS"]), float(z["CBAR_FS"])
Y_LABELPAD = float(z["Y_LABELPAD"]) if "Y_LABELPAD" in z.files else 28.0
CBAR_PAD = float(z["CBAR_PAD"]) if "CBAR_PAD" in z.files else 0.08
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "Times New Roman",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "cm",
    "axes.unicode_minus": False,
    "font.size": TICK_FS,
    "axes.labelsize": LABEL_FS,
})

x, ylog, Jmat, lams = z["x"], z["ylog"], z["Jmat"], z["lams"]
chunks = [tuple(int(v) for v in c) for c in z["chunks"]]
CMAP_LO, CMAP_HI = str(z["CMAP_LO"]), str(z["CMAP_HI"])
DEFAULT_LAM = float(z["DEFAULT_LAM"])
ELEV, AZIM = float(z["ELEV"]), float(z["AZIM"])
ZLIM, ZTICKS = tuple(z["ZLIM"]), list(z["ZTICKS"])
YTICK_LAMS = list(z["YTICK_LAMS"])
SURF_ALPHA, N_FINE = float(z["SURF_ALPHA"]), int(z["N_FINE"])
BOX_ASPECT, ZOOM = tuple(z["BOX_ASPECT"]), float(z["ZOOM"])
LW_DEF, LW_OTHER = float(z["LW_DEF"]), float(z["LW_OTHER"])
MS_DEF, MS_OTHER = float(z["MS_DEF"]), float(z["MS_OTHER"])
FIGSIZE = tuple(z["FIGSIZE"])

j_cmap = matplotlib.colors.LinearSegmentedColormap.from_list("br", [CMAP_LO, CMAP_HI])
j_norm_j = matplotlib.colors.Normalize(vmin=ZLIM[0], vmax=ZLIM[1])
yf = np.linspace(ylog[0], ylog[-1], N_FINE)
Jf = np.vstack([np.interp(yf, ylog, Jmat[:, j]) for j in range(Jmat.shape[1])]).T

fig = plt.figure(figsize=FIGSIZE)
ax = fig.add_subplot(111, projection="3d")
ax.computed_zorder = False
for a, b in chunks:
    xx, yy = np.meshgrid(x[a:b], yf)
    ax.plot_surface(xx, yy, Jf[:, a:b], cmap=j_cmap, norm=j_norm_j,
                    linewidth=0, antialiased=True, alpha=SURF_ALPHA, shade=False)
    for j in range(a, b):
        ax.plot(np.full(len(yf), x[j]), yf, Jf[:, j], color="0.4", lw=0.35)
    for i, lam in enumerate(lams):
        ax.plot(x[a:b], np.full(b - a, ylog[i]), Jmat[i, a:b],
                color="0.25", lw=LW_DEF if lam == DEFAULT_LAM else LW_OTHER,
                marker="o", ms=MS_DEF if lam == DEFAULT_LAM else MS_OTHER,
                markerfacecolor=j_cmap(j_norm_j(Jmat[i, a:b].mean())),
                markeredgecolor="0.2", markeredgewidth=0.25)
ax.view_init(elev=ELEV, azim=AZIM)
ax.set_proj_type("persp")
ax.set_box_aspect(BOX_ASPECT, zoom=ZOOM)
ax.set_xlim(x[0] - 0.4, x[-1] + 0.4)
ax.set_ylim(ylog[0], ylog[-1])
ax.set_zlim(*ZLIM)
ax.set_xticks([x[1], x[4], x[7]])
ax.set_xticklabels(["", "", ""], fontsize=TICK_FS)
ax.set_yticks(np.log10(YTICK_LAMS))
ax.set_yticklabels([rf"${v:g}$" for v in YTICK_LAMS], fontsize=TICK_FS)
ax.set_zticks(ZTICKS)
ax.set_zticklabels([rf"${v:g}$" for v in ZTICKS], fontsize=TICK_FS)
ax.tick_params(axis="x", pad=1, labelsize=TICK_FS)
ax.tick_params(axis="y", pad=8, labelsize=TICK_FS)
ax.tick_params(axis="z", pad=1, labelsize=TICK_FS)
ax.set_ylabel(r"$\Lambda$", fontsize=LABEL_FS, labelpad=Y_LABELPAD)
for xi, lab in zip((x[1], x[4], x[7]), (r"$\tau^{0}$", r"$\tau^{1}$", r"$\tau^{2}$")):
    ax.text(xi, ylog[0], ZLIM[0] - 1.2, lab, fontsize=TICK_FS,
            ha="center", va="top")
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.pane.fill = False
    axis.pane.set_edgecolor("0.75")
ax.grid(True, color="0.82", lw=0.4)
sm = plt.cm.ScalarMappable(cmap=j_cmap, norm=j_norm_j)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=CBAR_PAD, shrink=0.58)
cbar.set_label(r"$J_{\mathrm{hgdp}}$", fontsize=LABEL_FS)
cbar.set_ticks(ZTICKS)
cbar.ax.tick_params(labelsize=CBAR_FS)
HERE = Path(__file__).resolve().parent
fig.savefig(HERE / "j_shgdp_meaning_c.pdf", bbox_inches="tight", pad_inches=0.08)
fig.savefig(HERE / "j_shgdp_meaning_c.png", bbox_inches="tight", pad_inches=0.08, dpi=300)
plt.show()

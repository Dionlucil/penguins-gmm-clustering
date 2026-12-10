import nbformat as nbf, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Can a Gaussian mixture find penguin species without the labels?

Data: Palmer Penguins (Horst, Hill and Gorman, 2020), measurements of adult Adelie, Chinstrap and Gentoo penguins collected by Dr. Kristen Gorman at Palmer Station, Antarctica, 2007 to 2009. File `penguins.csv` from `github.com/allisonhorst/palmerpenguins` (CC0).

The question: if I hide the species column and fit a Gaussian mixture model to the four body measurements, does the number of clusters chosen by BIC match the three species, and how well do the clusters agree with the real labels? K-means with k = 3 is the comparison.
""")
code(r"""
import os, warnings, numpy as np, pandas as pd, matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score as ARI
pd.set_option("display.width", 140)
os.makedirs("data", exist_ok=True); os.makedirs("figures", exist_ok=True)
if not os.path.exists("data/penguins.csv"):
    import urllib.request
    urllib.request.urlretrieve("https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv", "data/penguins.csv")
raw = pd.read_csv("data/penguins.csv")
F = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
print("rows:", len(raw)); print(raw[F + ["sex"]].isna().sum().to_string())
d = raw.dropna(subset=F).reset_index(drop=True)
print("rows with all four measurements:", len(d))
print(d.species.value_counts().to_string())
print(d.groupby("species")[F].mean().round(1))
""")
md(r"""
## Method

The four measurements are standardised to mean 0 and variance 1, so body mass in grams does not dominate.

A Gaussian mixture with $K$ components models each penguin's measurement vector $x_i\in\mathbb{R}^4$ as
$$p(x_i)=\sum_{k=1}^{K}\pi_k\,\mathcal{N}(x_i\mid\mu_k,\Sigma_k),\qquad \sum_k\pi_k=1.$$

The parameters are fitted by expectation-maximisation. The E-step computes each component's responsibility for each point,
$$\gamma_{ik}=\frac{\pi_k\,\mathcal{N}(x_i\mid\mu_k,\Sigma_k)}{\sum_{j}\pi_j\,\mathcal{N}(x_i\mid\mu_j,\Sigma_j)},$$
and the M-step updates, with $N_k=\sum_i\gamma_{ik}$,
$$\pi_k=\frac{N_k}{n},\qquad \mu_k=\frac{1}{N_k}\sum_i\gamma_{ik}x_i,\qquad \Sigma_k=\frac{1}{N_k}\sum_i\gamma_{ik}(x_i-\mu_k)(x_i-\mu_k)^{\top}.$$

The number of components and the covariance shape (full, tied, diagonal, spherical) are chosen by the Bayesian information criterion, lower is better:
$$\mathrm{BIC}=-2\log\hat L+p\log n,$$
where $p$ is the number of free parameters. Each fit uses 10 random starts.

Agreement with species is measured by the adjusted Rand index (Hubert and Arabie, 1985). With $n_{ij}$ the count of penguins in cluster $i$ and species $j$, $a_i$ and $b_j$ the row and column totals,
$$\mathrm{ARI}=\frac{\sum_{ij}\binom{n_{ij}}{2}-\left[\sum_i\binom{a_i}{2}\sum_j\binom{b_j}{2}\right]/\binom{n}{2}}{\tfrac12\left[\sum_i\binom{a_i}{2}+\sum_j\binom{b_j}{2}\right]-\left[\sum_i\binom{a_i}{2}\sum_j\binom{b_j}{2}\right]/\binom{n}{2}}.$$
ARI is 1 for a perfect match and about 0 for random labels. The species labels are used only for this score, never for fitting.
""")
code(r"""
X = StandardScaler().fit_transform(d[F]); y = d.species.values
rows = []
for cov in ["full", "tied", "diag", "spherical"]:
    for k in range(1, 9):
        g = GaussianMixture(k, covariance_type=cov, n_init=10, random_state=0).fit(X)
        rows.append(dict(cov=cov, k=k, bic=g.bic(X), ari=ARI(y, g.predict(X)) if k > 1 else 0.0))
B = pd.DataFrame(rows)
bic = B.pivot(index="k", columns="cov", values="bic").round(1)
print(bic)
best = B.loc[B.bic.idxmin()]
print("\nlowest BIC: covariance =", best["cov"], "| k =", int(best.k), "| BIC = %.1f" % best.bic, "| ARI vs species = %.3f" % best.ari)
print("\nfive lowest BIC models:"); print(B.nsmallest(5, "bic").round(3).to_string(index=False))
B.to_csv("results_bic.csv", index=False)
""")
code(r"""
NAVY="#111b2e"; OR_="#e2552f"; BL="#2c6fbb"; GR="#7a8aa6"; TL="#2a9d8f"; GD="#c9a227"
cc = {"full":OR_, "tied":BL, "diag":TL, "spherical":GD}
fig, ax = plt.subplots(figsize=(8, 4.4))
for cov in bic.columns: ax.plot(bic.index, bic[cov], marker="o", color=cc[cov], label=cov)
ax.axvline(3, color=GR, lw=.8, ls="--"); ax.set_xlabel("number of components K"); ax.set_ylabel("BIC (lower is better)")
ax.set_title("BIC by number of components and covariance shape"); ax.legend(frameon=False); ax.spines[["top","right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figures/bic_curve.png", dpi=140); plt.show()
""")
md(r"""
## The chosen model against the real species

Below, the lowest-BIC model and the best three-component model are cross-tabulated against species, next to K-means with $k=3$.
""")
code(r"""
gb = GaussianMixture(int(best.k), covariance_type=best["cov"], n_init=10, random_state=0).fit(X); lb = gb.predict(X)
b3 = B[B.k == 3].nsmallest(1, "bic").iloc[0]
g3 = GaussianMixture(3, covariance_type=b3["cov"], n_init=10, random_state=0).fit(X); l3 = g3.predict(X)
km = KMeans(3, n_init=10, random_state=0).fit(X); lk = km.labels_
print("lowest-BIC model (%s, K=%d) vs species:" % (best["cov"], int(best.k))); print(pd.crosstab(lb, y))
print("\nbest K=3 GMM (%s) vs species:" % b3["cov"]); print(pd.crosstab(l3, y))
print("\nK-means k=3 vs species:"); print(pd.crosstab(lk, y))
def miss(lab):
    t = pd.crosstab(lab, y); return int(len(y) - t.max(axis=1).sum())
S = pd.DataFrame({
    "model": ["GMM lowest BIC (%s, K=%d)" % (best["cov"], int(best.k)), "GMM K=3 (%s)" % b3["cov"], "K-means k=3"],
    "ARI": [ARI(y, lb), ARI(y, l3), ARI(y, lk)],
    "penguins outside their cluster's majority species": [miss(lb), miss(l3), miss(lk)]})
print(); print(S.round(3).to_string(index=False)); S.to_csv("results_summary.csv", index=False)
if int(best.k) > 3 and "sex" in d:
    print("\nlowest-BIC clusters vs species and sex:"); print(pd.crosstab(lb, [d.species, d.sex.fillna("unknown")]))
""")
code(r"""
sp_col = {"Adelie":OR_, "Chinstrap":BL, "Gentoo":TL}
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True, sharey=True)
for s in sp_col: m = y == s; ax[0].scatter(d.bill_length_mm[m], d.bill_depth_mm[m], s=16, color=sp_col[s], label=s, alpha=.8)
ax[0].set_title("True species (hidden from the model)"); ax[0].legend(frameon=False)
pal = [OR_, BL, TL, GD, NAVY, GR, "#8e44ad", "#16a085"]
# relabel clusters by majority species for consistent colours where possible
for c in np.unique(l3):
    m = l3 == c; maj = pd.Series(y[m]).mode()[0]
    ax[1].scatter(d.bill_length_mm[m], d.bill_depth_mm[m], s=16, color=sp_col[maj], alpha=.8, label="cluster %d (mostly %s)" % (c, maj))
wrong = pd.Series(l3).map({c: pd.Series(y[l3 == c]).mode()[0] for c in np.unique(l3)}).values != y
ax[1].scatter(d.bill_length_mm[wrong], d.bill_depth_mm[wrong], s=70, facecolors="none", edgecolors="black", lw=1.2, label="not the majority species")
ax[1].set_title("GMM, K=3 (%s covariance)" % b3["cov"]); ax[1].legend(frameon=False, fontsize=8)
for a_ in ax: a_.set_xlabel("bill length (mm)"); a_.spines[["top","right"]].set_visible(False)
ax[0].set_ylabel("bill depth (mm)")
plt.tight_layout(); plt.savefig("figures/clusters_vs_species.png", dpi=140); plt.show()
print("penguins circled:", int(wrong.sum()))
print(d.loc[wrong, ["species", "island", "sex"] + F].to_string())
""")
md(r"""
## How stable is the answer?

I refit both selection steps on 200 bootstrap resamples of the penguins. For each resample I record which $K$ and covariance shape get the lowest BIC, and the ARI of that model's labels on the full data. This shows how much the "number of species" found depends on which penguins happened to be measured. To keep run time down, each bootstrap fit uses 3 random starts and $K$ from 1 to 6.
""")
code(r"""
rng = np.random.default_rng(1); boot = []
for r in range(200):
    idx = rng.integers(0, len(X), len(X)); Xb = X[idx]; bestb = None
    for cov in ["full", "tied", "diag", "spherical"]:
        for k in range(1, 7):
            g = GaussianMixture(k, covariance_type=cov, n_init=3, random_state=r).fit(Xb); s = g.bic(Xb)
            if bestb is None or s < bestb[0]: bestb = (s, cov, k, g)
    boot.append(dict(cov=bestb[1], k=bestb[2], ari=ARI(y, bestb[3].predict(X)) if bestb[2] > 1 else 0.0))
Bt = pd.DataFrame(boot); Bt.to_csv("results_bootstrap.csv", index=False)
print("chosen K across 200 resamples:"); print(Bt.k.value_counts().sort_index().to_string())
print("\nchosen covariance:"); print(Bt["cov"].value_counts().to_string())
print("\nARI of the chosen model: median %.3f, 5th to 95th percentile %.3f to %.3f" % (Bt.ari.median(), Bt.ari.quantile(.05), Bt.ari.quantile(.95)))
print("share of resamples choosing K = 3: %.1f%%" % (100 * (Bt.k == 3).mean()))
""")
md(r"""
## What the numbers say

BIC prefers four components with a shared (tied) covariance, not three. Gentoo penguins form one clean cluster, Chinstraps nearly one, and the Adelie penguins split in two, partly along sex lines (one Adelie cluster is 57 female and 33 male, the other 16 female and 39 male). Against species, this model scores ARI 0.753.

If $K$ is fixed at 3, the tied-covariance mixture matches species with ARI 0.960, and only 5 of 342 penguins fall outside their cluster's majority species (four female Chinstraps and one male Adelie). K-means with $k=3$ scores 0.793 and misplaces 29, because its round, equal-sized clusters cannot follow the elongated, correlated shape of each species.

On 200 bootstrap resamples, BIC chose $K=3$ only 11.5% of the time and $K=4$ half the time. So the mixture model separates species well once told there are three, but BIC alone does not recover the number of species from these measurements.
""")
md(r"""
## Reading the results

The species labels were used only to score the clusters. A few things limit what this shows. Penguins of the same species differ by sex, so a mixture can find sex-within-species groups as readily as species, and BIC has no idea which split we care about. The Gaussian shape is an assumption; BIC rewards fit to that shape, not agreement with biology. The data are one study on three islands, with two rows dropped for missing measurements, and the bootstrap draws from the same 342 birds, so it shows sampling sensitivity, not how the method would do on other species. The bootstrap search stopped at $K=6$, and 34 of the 200 resamples chose that upper limit, so for those the true BIC minimum may be higher.
""")
nb.cells = C
nbf.write(nb, "penguins_gmm.ipynb")

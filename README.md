# Can a Gaussian mixture find penguin species without the labels?

I hide the species column of the Palmer Penguins data, fit Gaussian mixture models to four body measurements, and check two things: whether BIC picks three clusters, and how well the clusters match the real species. K-means with k = 3 is the comparison.

## Data

Palmer Penguins (Horst, Hill and Gorman, 2020), collected by Dr. Kristen Gorman at Palmer Station, Antarctica, 2007 to 2009. File `penguins.csv` from https://github.com/allisonhorst/palmerpenguins (CC0). 344 penguins; 2 rows have no measurements and are dropped, leaving 342 (Adelie 151, Gentoo 123, Chinstrap 68). Features: bill length, bill depth, flipper length, body mass, standardised. The notebook downloads the file if `data/` is empty.

## Method

Gaussian mixture, p(x) = sum_k pi_k N(x | mu_k, Sigma_k), fitted by expectation-maximisation (scikit-learn), K from 1 to 8 with full, tied, diagonal and spherical covariance, 10 random starts each. The model is chosen by BIC = -2 log L + p log n. Agreement with species is the adjusted Rand index (ARI): 1 is a perfect match, about 0 is random. Species labels are used only for scoring. Stability: 200 bootstrap resamples, repeating the BIC choice over K from 1 to 6 with 3 starts each.

## Results

| Model | ARI | Penguins outside their cluster's majority species |
|---|---|---|
| Gaussian mixture, lowest BIC (tied, K = 4) | 0.753 | 6 |
| Gaussian mixture, K = 3 (tied) | 0.960 | 5 |
| K-means, k = 3 | 0.793 | 29 |

BIC prefers four clusters. Gentoo form one clean cluster, Chinstraps nearly one, and the Adelie penguins split in two, partly along sex lines (57 female and 33 male in one, 16 female and 39 male in the other). With K fixed at 3, the tied mixture misplaces 4 female Chinstraps and 1 male Adelie. On 200 bootstrap resamples, BIC chose K = 3 in 11.5% and K = 4 in 50%; the ARI of the chosen model had median 0.750 (5th to 95th percentile 0.537 to 0.953).

## Caveats

- One study on three islands. The bootstrap reuses the same 342 birds, so it measures sampling sensitivity, not performance on other species.
- BIC rewards fit to a Gaussian shape. Sex within a species is as valid a split for it as species, so BIC is not a species counter.
- The bootstrap search stopped at K = 6, and 34 of 200 resamples chose that limit.
- Each fit uses a fixed number of random starts; a different optimiser run could move a few borderline penguins.

## Files

- `penguins_gmm.ipynb`: the analysis with outputs
- `build.py`: builds the notebook, `cards.py`: draws the four summary cards
- `results_bic.csv`, `results_summary.csv`, `results_bootstrap.csv`
- `figures/`, `cards/`

Python 3.10, pandas, numpy, scikit-learn, matplotlib.

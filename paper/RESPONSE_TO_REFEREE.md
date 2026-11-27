# Point-by-Point Response to the Referee

We thank the referee for a thorough, constructive, and insightful review that significantly sharpened the photometric definitions, experimental transparency, and scientific framing of our manuscript. All revisions have been implemented on the `paper/referee-polish` branch while preserving all benchmark datasets, evaluation protocols, and numerical results unchanged. A red/blue marked-up comparison against the pre-referee manuscript (`paper/polish-v3`) is provided in `manuscript_diff_polish_to_referee.pdf`.

---

## Response to Major Comments

### M1. Physical meaning of the "scalar albedo" $A$ and absence of an explicit solar phase function
> *Specify upfront in Sect. 3.2 that $A$ is a relative (pseudo-)albedo absorbing brightness scaling and the campaign-mean phase function, and that Eq. (3) omits an explicit phase function $f(\alpha)$.*

**Response:** Agreed. We revised the Abstract, Introduction, Sect. 3.2, and Conclusions to refer explicitly to a *relative scalar albedo*. In Sect. 3.2, immediately before and after Eqs. (2)–(3), we now explain that because the inputs are linearly rescaled per dataset or kept in archived DN without absolute radiometric calibration (Sect. 4.1), $a_k$ represents a relative pseudo-albedo absorbing the dataset brightness scale and campaign-mean phase function rather than a physical normal or Bond albedo. We also note upfront that Eq. (3) is a single-parameter lunar-Lambert *disc function* without an explicit phase function $f(\alpha)$, so on wide-phase sequences such as Bennu ($\alpha=26^\circ$–$60^\circ$) $L$ acts as an effective parameter absorbing inter-frame phase darkening (cross-referencing Sect. 5.2).

### M2. Transparency of bundle-adjustment tie-point usage and separation of full-pipeline versus photometric gains
> *Clarify shared tie-point usage across all methods, note the minor evaluation caveat of full-campaign bundle adjustment, and signpost in Sect. 5.1 that Table 4 compares complete pipelines whereas Table 7 isolates photometric gains.*

**Response:** Agreed.
1. In Sect. 4.2, we now state explicitly that the identical COLMAP-refined poses, sparse tie points, reference-free post-processing alignment, and evaluation registration are applied to PCGS and every competing baseline, and we candidly acknowledge that retaining held-out frames in full-campaign bundle adjustment mirrors operational optical navigation while remaining a minor evaluation caveat (with minimal effect on the scalar normal offset aggregated over thousands of tie points).
2. In the opening paragraph of Sect. 5.1, we added an explicit signpost clarifying that Table 4 evaluates complete pipelines (including silhouette supervision, terminator masking, and pixel-centre alignment in PCGS) whereas the controlled leave-one-out ablations in Sect. 5.4 (Table 7) isolate the photometric gain from pipeline effects.

### M3. Methodological precision in Section 3
> *Clarify stop-gradient motivation for $\theta_p$ and $\gamma$, conservative PSNR bound under $V_p=1$, physical rationale for the $1.5\times$ crescent margin in Eq. (6), definition of $\delta>0$ and the 2 m occlusion check in Eq. (8), and watertight/unmeasured implications of fairing in Sect. 3.5.*

**Response:** All four clarifications have been incorporated:
1. **Sects. 3.2 and 5.3:** We now explain that stopping gradients into $\theta_p$ prevents noisy normal gradients from distorting the self-shadow bias, stopping gradients across $\gamma$ keeps the binary shadow gate stable, and rendering held-out views unshadowed ($V_p=1$) makes PCGS's reported test PSNR a conservative lower bound on shadowed rendering fidelity (Sect. 5.3).
2. **Sect. 3.3 (Eq. 6):** We added a sentence explaining that the $1.5$ multiplier and 5-pixel margin accommodate non-spherical asteroid elongation, concavities, and limb topography (such as Itokawa's lobes and Ryugu's or Bennu's equatorial ridges) extending beyond an inscribed sphere.
3. **Sect. 3.4 (Eq. 8):** We now define $\delta>0$ explicitly as the perpendicular plane distance from camera $r$ and clarify that the 2 m check tests multi-view depth consistency (occlusion) after back-projection between views $r$ and $n$.
4. **Sect. 3.5:** We added an explicit statement that screened Poisson meshing combined with TSDF-guided biharmonic fairing guarantees a closed, watertight manifold surface suitable for exact enclosed-volume integration, while faired vertices represent smoothly interpolated, unmeasured geometry that should be flagged operationally.

### M4. Physical explanation of Bennu's $32.8^\circ$ normal error and explicit volume-error sign convention
> *Expand the physical explanation for the $\sim 30^\circ$ Bennu normal scatter relative to the 0.88 m OLA mesh across all optical methods, and explicitly define the volume-error sign convention in Table 5 and Sect. 5.1.*

**Response:** Agreed.
1. In both Sect. 5.1 and Sect. 6.1, we now explain explicitly that the $0.88$~m OLA v21 reference resolves steep sub-metre to metre-scale boulder facets whose local normals vary rapidly below the 2–3-pixel lateral resolution limit of $0.62$–$2.60$~m per pixel optical images; consequently, *any* optical reconstruction from this MapCam sequence incurs $\sim 30^\circ$ facet-level normal scatter relative to OLA ($32.8^\circ$ for PCGS vs. $33.1^\circ$–$53.3^\circ$ for baselines) even when positional accuracy is sub-metre ($0.62$~m).
2. In both Table 5's `\tablefoot` and Sect. 5.1 prose, we now explicitly define enclosed volume error as $(V_\mathrm{rec}-V_\mathrm{ref})/V_\mathrm{ref}$, stating that positive values indicate a larger reconstructed volume than the reference.

### M5. Qualification of headline claims and single-split held-out caveat
> *Qualify "sub-metre accuracy" in Abstract and Conclusions with the full-rotation early-rendezvous regime and polar caveat; note in Sect. 6.4 that Ryugu ($7^\circ$) is the only fully held-out campaign and has a single split.*

**Response:** Agreed.
1. In the Abstract (`Conclusions`) and Sect. 7 (`Conclusions`), we qualified the headline claim to *sub-metre mean accuracy from roughly 50 full-rotation early-rendezvous images* (and in Sect. 7 specified *with SPICE-initialised poses* and reiterated the operational requirement to flag weakly observed polar caps and faired concavities as unmeasured).
2. In Sect. 6.4 (`Limitations and future work`), we explicitly stated that Ryugu ($7^\circ$) is the only campaign completely held out from hyperparameter selection and was evaluated on a single split, so no split-to-split dispersion is reported for it.

---

## Response to Minor and Editorial Comments

- **m1:** Unified "novel view synthesis" in Sect. 4.3 to "novel-view synthesis" throughout the manuscript.
- **m2:** Specified "Ryugu ($19^\circ$)" when quoting the $0.62$~m benchmark result in the Abstract.
- **m3:** Clarified in Sect. 1 that PCGS complements late-mission SPG, SPC, and laser altimetry by serving the early-arrival turnaround window.
- **m4:** Added a concise note in Sect. 2.1 that SPC integrates dense networks of local digital terrain maps (maplets) into global models.
- **m5:** Replaced `$1024^2$ Sun view` in Table 3 with `$1024\times 1024$ Sun view` for consistency with the text.
- **m6:** Clarified "narrow zero-centred error distributions" as "narrow zero-centred signed distance distributions" in Sect. 5.2 (matching Fig. 7c).
- **m7:** Clarified in Sect. 5.2 that the learned $L$ values are effective global disc-function weights inferred from linearly scaled or archived-DN imagery rather than radiometrically calibrated inversions, and agree *qualitatively* with the empirical trend of McEwen (1991).
- **m8:** Made the first-split gain-attribution arithmetic explicit in Sect. 5.4.1 (`0.90 -> 0.78 -> 0.60 m`, i.e. `0.18/0.30 = 60%` on Itokawa; `0.72 -> 0.65 -> 0.62 m`, i.e. `0.03/0.10 = 30%` on Ryugu).
- **m9:** Added a concise reminder in Sect. 5.1 contrasting one-sided vertex errors (Mean, RMSE) with area-uniform metrics (Chamfer, F@1 m).
- **m10:** Tightened Sect. 7 (`Conclusions`) to synthesise accuracy, ablations, operational scope, and future work concisely without verbatim repetition of Sect. 5.

s = open('response_referee.tex').read()
R = [
(r" (Reference numbers in this letter follow the original manuscript; Ghosh and Mila, Ref.~[7] there, is Ref.~[11] in the revised version.)", r""),
(r"that we now present in the main text (new Fig.~4c and SM Sec.~S8).", r"that we now state explicitly in the main text (with details in SM Fig.~S3)."),
(r"We fully accept this criticism and have replaced Fig.~3 by a quantitative crossover diagram (reproduced below). It contains:",
 r"We fully accept this criticism and have turned Fig.~3 into a quantitative crossover diagram (reproduced below). It now contains:"),
(r"\item an overlay of features extracted independently from different observables on the susceptibility map: the $\chi_m=0.02$ contour bounding the incompressible plateaus, the local maxima of $C(T)$ at fixed $h$, and the maxima of $\chi_m(h)$ at fixed $T$;",
 r"\item the same set of features, extracted independently from different observables, overlaid on the susceptibility, heat capacity and entropy maps: the $\chi_m=0.02$ contour bounding the incompressible plateaus and the local maxima of $C(T)$ at fixed $h$;"),
(r"\item line cuts at $T=0.01J$ and $0.005J$ of $\chi_m(h)$, $C(h)$ and $s(h)$.", r"\item line cuts at $T=0.005J$ of $\chi_m(h)$, $C(h)$ and $s(h)$ (new SM Fig.~S5)."),
(r"vanishes at both plateau edges defined by $m_z$ (Fig.~4a inset).", r"vanishes at both plateau edges defined by $m_z$ (SM Fig.~S4B)."),
(r"\includegraphics[width=\textwidth]{Figures/Fig3_crossover.pdf}", r"\includegraphics[width=\textwidth]{Figures/Fig3_heatmaps_v2.pdf}"),
(r"we now show the BP correlation length versus temperature (new SM Fig.~S4).", r"we now show the BP correlation length versus temperature (new SM Fig.~S6B)."),
(r"\includegraphics[width=0.5\textwidth]{Figures/Fig2_h0.pdf}", r"\includegraphics[width=0.75\textwidth]{Figures/Fig2_new.pdf}"),
(r"as shown in the new Fig.~2b (below).", r"as shown in the new Fig.~2B (below)."),
(r"We thank the Referee for this important suggestion. The revised manuscript now distinguishes three scales throughout, and they are summarized graphically in the new Fig.~1d.",
 r"We thank the Referee for this important suggestion. The revised manuscript now distinguishes three scales:"),
(r"in SM Sec.~S4. We separate it", r"in the SM. We separate it"),
(r"which bounds the magnetic contribution to $C$ to a few percent (inset of Fig.~2a).", r"which bounds the magnetic contribution to $C$ to a few percent (SM Fig.~S4A)."),
(r"with an activation gap that vanishes at the plateau edges (Fig.~4a inset).", r"with an activation gap that vanishes at the plateau edges (SM Fig.~S4B)."),
(r"We have added a dedicated Sec.~S2 to the SM, with a new figure (Fig.~S2) and a convergence table (Table~S1). In summary:",
 r"We have added a section ``Accuracy and convergence'' to the SM, with a new figure (Fig.~S2) and a convergence table (Table~S1). In summary:"),
(r"We have added SM Sec.~S3 and Fig.~S3.", r"We have added an SM section on the six-site unit cell (Fig.~S6A)."),
(r"This comparison now leads to two of the central conclusions of the paper and has been moved into the main text (Fig.~4c), with a summary table in SM Sec.~S8.",
 r"This comparison now leads to two of the central conclusions of the paper, which we state in the main text and spell out next to the comparison in the SM (Fig.~S3)."),
(r"Yes, and this led to new physics in the revision (main text section ``Three energy scales'', new Fig.~1d, SM Secs.~S4 and S5).",
 r"Yes, and this led to new physics in the revision (main text, zero-field results; SM section ``Energy scales and the crystal selection temperature'' and Fig.~S4)."),
(r"comparing the decay of $C$ and $\chi_m$ (inset of Fig.~2a), and exact diagonalization of a 24-spin cluster supports it (SM Sec.~S5).",
 r"comparing the decay of $C$ and $\chi_m$ (SM Fig.~S4A), and exact diagonalization of a 24-spin cluster supports it (SM)."),
]
for a, b in R:
    assert a in s, a[:80]
    s = s.replace(a, b)
# point 2: correlator panel kept with clarified caption
a = s[s.index(r"Our tree-like BP environments do not capture the power-law tails."):s.index(r"These tails do not affect the converged thermodynamic quantities.")]
s = s.replace(a, r"Our tree-like BP environments do not capture the power-law tails, and we now state explicitly in the text and in the caption of Fig.~1D that the pair-occupation correlator shown there is computed with BP environments and reflects only the short-distance correlations. ")
# summary of changes
a = s[s.index(r"\textbf{\large Summary of changes}"):s.index(r"\end{document}")]
s = s.replace(a, r"""\textbf{\large Summary of changes}
\end{center}
All changes are marked in red; the structure and text of the manuscript are otherwise unchanged.
\begin{itemize}
\item Abstract, introduction, model and conclusion: the finite-temperature claims are stated precisely, including the crystal-selection temperature $T^{*}$ and the complementary relation to the $T=0$ results of Ref.~[7]. The argument for the absence of a transition based on a smooth $C(T)$ was removed, as was the statement attributing the crystals of Ref.~[7] to their unit cell and initial states. ``Phase diagram'' was replaced by ``crossover diagram''.
\item Results at zero field: convergence of the residual entropy to the Bethe (BP) and honeycomb (loop-corrected) dimer entropies; distinction between singlet and triplet gaps; free-energy comparison with the crystal of Ref.~[7] giving $T^{*}$; clarified discussion of the six-site unit cell and of the BP correlator.
\item Results in a field: overlay of crossover features from different observables; residual entropy $\simeq\frac16\ln2$ and magnetic gap of the $\frac12$ plateau; entropy release in the $\frac13$ plateau; the states of Ref.~[7] for $2.0\lesssim h/J\lesssim2.6$ are not ground states; converged switching anomaly.
\item \textbf{Fig.~1C}: entropy with inset showing convergence to the Bethe and honeycomb dimer entropies; formula in Fig.~1B restricted to $T^{*}\lesssim T\ll\Delta_s$. \textbf{Fig.~2}: specific heat with singlet-gap fit, and new free-energy panel giving $T^{*}$ (the energy panel moved to the SM). \textbf{Fig.~3}: crossover features overlaid on all heat maps, with bond-dimension error bars; labeled inset in A. \textbf{Fig.~4}: regenerated, with labeled insets.
\item SM: new sections ``Accuracy and convergence'' (Fig.~S2, Table~S1), ``Energy scales and the crystal selection temperature'' (Fig.~S4, exact diagonalization), ``Crossover features at fixed temperature'' (Fig.~S5) and ``Six-site unit cell and BP correlation length'' (Fig.~S6); conclusions added to the comparison with CTMRG (Fig.~S3) and to the one-third plateau (Fig.~S7).
\item Bond dimension renamed $D$ throughout; Ref.~[7] updated to its published version; references added on the Bethe dimer entropy and the Coulomb phase.
\end{itemize}

""")
open('response_referee.tex', 'w').write(s)
print('ok')

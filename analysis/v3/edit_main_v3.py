s = open('main_nosupp.tex').read()
G = r'\cite{ghosh2025simplexcrystalgroundstate}'
R = [
# abstract
(r"\rev{: the residual entropy matches the dimer entropy of the honeycomb lattice down to our lowest temperatures, and a direct free-energy comparison shows that a crystalline ground state can only be selected out of this manifold below $T^{*} \approx 4\times 10^{-3}J$}.",
 r"\rev{: the residual entropy matches the dimer entropy of the honeycomb lattice and is retained down to the lowest temperature we reach, $T = 2\times10^{-3}J$}."),
# intro
(r" \rev{Comparing free energies, we show this liquid is the equilibrium state above $T^{*} \approx 4\times10^{-3}J$, below which the crystal of Ref.~" + G + r" can take over.}",
 r" \rev{Its entropy is retained down to $T = 2\times10^{-3}J$, so any selection of one of the crystalline states of Ref.~" + G + r" must occur below this temperature.}"),
# model
(r"\rev{ above a temperature $T^{*}$, below which one of the crystalline states of Ref.~" + G + r" can be selected. Near the $m_z = 1/2$ plateau, however, our energies lie below those of Ref.~" + G + r".}",
 r"\rev{ down to the lowest temperature we reach, $T = 2\times10^{-3}J$. Whether one of the crystalline states of Ref.~" + G + r" is selected at still lower temperatures is beyond the reach of our calculations.}"),
# methods
(r"\rev{As we cool from a symmetric state, our ansatz cannot spontaneously nucleate symmetry breaking, so we compare free energies directly with symmetry-broken competitors. Convergence in $D$ and with loop corrections is detailed in the Appendix.}",
 r"\rev{As we cool from a symmetric state, our ansatz does not spontaneously break the lattice symmetries, so we base our conclusions on the entropy and its convergence with $D$ rather than on the absence of an order parameter. Convergence in $D$ and with loop corrections is detailed in the Appendix.}"),
# figures
(r"{Figures/Fig1_v2.pdf}", r"{Figures/Fig1_v3.pdf}"),
(r"\rev{($T^{*} \lesssim T \ll \Delta_s$)}", r"\rev{($T \ll \Delta_s$)}"),
(r"\textbf{C)} Entropy per spin as a function of $T/J$.", r"\textbf{C)} Entropy per spin as a function of $T/J$ \rev{($D = 128$)}."),
(r"{Figures/Fig2_new.pdf}", r"{Figures/Fig2_v3.pdf}"),
(r"\caption{\textbf{A)} Specific heat $C_v$ as a function of temperature for different values of the bond dimension $\rev{D}$. Inset: estimate of the \rev{singlet} gap $\rev{\Delta_s} \approx 0.22J$ via the low temperature fit $C_{v} \rev{/\beta^{2}} = Ae^{- \rev{\Delta_s} \beta}$. \rev{\textbf{B)} Loop-corrected free energy density of the liquid relative to the energy $e_c$ of the simplex crystal of Ref.~" + G + r", for different $D$. The liquid is favored above $T^{*} = 3.8\times10^{-3}J$. Dotted: $D = 128$ cooled below $T^{*}$, which continues on a supercooled branch.}}",
 r"\caption{\textbf{A)} Specific heat $C_v$ as a function of temperature for different values of the bond dimension $\rev{D}$. \rev{\textbf{B)} Low temperature BP entropy density for $D = 64, 96, 128$. The decrease at the lowest temperatures shrinks rapidly with $D$; for $D = 128$ the residual entropy is constant to within $1\%$ down to $T = 2\times10^{-3}J$. Dotted: Bethe-lattice dimer entropy $\lambda_{\rm B}/3$.}}"),
(r"{Figures/Fig3_heatmaps_v2.pdf}", r"{Figures/Fig3_v3.pdf}"),
(r" \rev{Inset: zoom on the $1/3$ and $1/2$ plateaus.}", r""),
(r" \rev{Overlaid on B--D: the contour $\chi_m = 0.02$ (dashed), maxima of $C_v(T)$ at fixed $h$ (dots), and the formation temperatures at $h = 0, 2.25J$ and the switching point at $h = 2.025J$, with their spread over $D = 96$--$144$ (diamonds).}", r""),
(r"{Figures/Fig4_v2.pdf}", r"{Figures/Fig4_v3.pdf}"),
(s[s.index(r"\caption{\textbf{A)} Specific heat versus temperature at the interface"):s.index(r"\label{Fig:SpecificMags}")],
 r"\caption{\rev{\textbf{A)} Specific heat and \textbf{B)} entropy density versus temperature for a field strength within the $m_z=1/2$ plateau, for various bond dimensions; the dashed line is loop corrected ($D = 128$). The residual entropy, converged in bond dimension and weakly increased by a loop correction, signals a massive extensive degeneracy of the low energy manifold; dotted: $\frac{1}{6}\ln 2$. \textbf{C)} Specific heat and \textbf{D)} magnetization density versus temperature at the interface between the $m_z = 1/3$ and $m_z = 1/2$ plateaus.}}" + "\n"),
# results text
(r"which we address via the free energy below.}", r"which we address through the entropy below.}"),
(r"The specific heat $C_v$ is displayed in Fig.~\ref{Fig:h0_energy_cv}\rev{A} for iTNS bond dimensions up to $\rev{D} = 196$, along with a numerical estimate for the gap $\rev{\Delta_s} = 0.22(1)J$ of the state obtained by fitting",
 r"The specific heat $C_v$ is displayed in Fig.~\ref{Fig:h0_energy_cv}\rev{A} for iTNS bond dimensions up to $\rev{D} = 196$\rev{. We estimate} the gap $\rev{\Delta_s} = 0.22(1)J$ of the state \rev{by} fitting"),
(r"for a gapped system. We find the heat capacity", r"for a gapped system \rev{(Appendix, Fig.~S4)}. We find the heat capacity"),
(s[s.index(r"\rev{As we measure the free energy directly"):s.index(r"\paragraph*{Results, Finite") if r"\paragraph*{Results, Finite" in s else s.index(r"\textit{Finite magnetic field")],
 r"\rev{If the crystalline manifold were split by a small energy scale, one of the crystals of Ref.~" + G + r" would be selected on cooling and the residual entropy would be released. To test this, we extended our calculations down to $T = 2\times10^{-3}J$ (Fig.~\ref{Fig:h0_energy_cv}B). At small bond dimension the entropy does decrease at the lowest temperatures, but this decrease shrinks rapidly with $D$: between $T = 10^{-2}J$ and $2\times10^{-3}J$ the entropy drops by $45\%$, $4\%$ and $1\%$ for $D = 64, 96$ and $128$, while the energy for $D = 128$ changes by only $2\times10^{-6}J$. Any splitting of the manifold, and hence any transition out of the liquid---including one of Kosterlitz–Thouless type, which would also release entropy---therefore lies below $2\times10^{-3}J$, more than an order of magnitude below $T_f$ and two below the singlet gap.}" + "\n\n"),
(r"\rev{. As the thermal energy can never lie below the ground state energy, the states reported in Ref.~" + G + r" for $2.0 \lesssim h/J \lesssim 2.6$ cannot be ground states.}",
 r"\rev{. As the thermal energy is bounded below by the ground state energy, this indicates that states of lower energy than those reported in Ref.~" + G + r" exist for $2.0 \lesssim h/J \lesssim 2.6$.}"),
(r"(see Fig. \ref{Fig:SpecificMags}A) leading to", r"(see Fig. \ref{Fig:SpecificMags}\rev{C,D}) leading to"),
(r"appears continuous (red dotted line, Fig. \ref{Fig:HeatMaps}).", r"appears continuous (\rev{dashed} line, Fig. \ref{Fig:HeatMaps}\rev{A})."),
(r"(red dotted line, Fig.~\ref{Fig:HeatMaps}(a))", r"(\rev{dashed} line, Fig.~\ref{Fig:HeatMaps}\rev{A})"),
(r"\rev{, and we show that the zero-field liquid is the equilibrium state down to $T^{*} \approx 4\times10^{-3}J$, below which the crystalline ground state of Ref.~" + G + r" can take over}",
 r"\rev{, which is retained down to the lowest temperature we reach, $T = 2\times10^{-3}J$}"),
]
for a, b in R:
    assert a in s, 'MISSING: ' + a[:90]
    s = s.replace(a, b)
open('main_nosupp.tex', 'w').write(s)
print('ok', s.count('T^{*}'), 'T* left;', s.count('e_c'), 'e_c left')

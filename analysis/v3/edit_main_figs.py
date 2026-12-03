"""Second pass on top of edit_main_surgical.py: new figures and captions, plateau diagram and stability text."""
import sys
fn = sys.argv[1]
s = open(fn).read()
G = r'\cite{ghosh2025simplexcrystalgroundstate}'
R = [
(r"The dark regions (whose boundaries are marked) are associated", r"The dark regions are associated"),
# entropy statement now points to Fig. 2B
(r"the entropy at our largest bond dimension is constant to within ENTROPY_PERCENT (Fig.~\ref{Fig:h0_panels}C)",
 r"the entropy at our largest bond dimension is constant to within $1\%$ (Fig.~\ref{Fig:h0_energy_cv}B)"),
# Fig. 1
(r"{Figures/Fig1_new.pdf}", r"{Figures/Fig1_v3.pdf}"),
(r"\textbf{C)} Entropy per spin as a function of $T/J$. In the $T\to 0$ limit, the loop corrected residual entropy is in good agreement with that for dimer coverings of the honeycomb lattice \cite{Kastelyn1961, Temperley1961}.",
 r"\textbf{C)} Entropy per spin as a function of $T/J$ \rev{($D=128$)}. \rev{At low temperatures}, the loop corrected residual entropy is in good agreement with that for dimer coverings of the honeycomb lattice \cite{Kastelyn1961, Temperley1961}\rev{, $\lambda/3$. Inset: residual entropy at $T=0.01J$ versus $1/D$; the BP value approaches the dimer entropy of the Bethe lattice, $\lambda_{\rm B}/3$~\cite{schrijver1998counting, vontobel2013bethe}}."),
# Fig. 2
(r"{Figures/Fig2_new.pdf}", r"{Figures/Fig2_v3.pdf}"),
(s[s.index(r"\caption{\textbf{A)} Energy density $e/J$ as a function of temperature"):s.index(r"\label{Fig:h0_energy_cv}")],
 r"\caption{\rev{\textbf{A)} Specific heat $C_v$ as a function of temperature for different values of the bond dimension $D$. \textbf{B)} Low temperature (BP) entropy density for $D = 64, 96, 128$; dotted, $\lambda_{\rm B}/3$. The decrease at the lowest temperatures shrinks rapidly with $D$.}}" + "\n"),
(r"The energy density of $e/J = -0.498..$ (see Fig. \ref{Fig:h0_energy_cv}A)", r"The energy density of $e/J = -0.498..$ (see \rev{Appendix})"),
(r"Figure~\ref{Fig:h0_energy_cv}A shows the energy density as a function of temperature.", r"\rev{The energy density as a function of temperature is shown in the Appendix.}"),
(r"The specific heat $C_v$ is displayed in Fig.~\ref{Fig:h0_energy_cv}B", r"The specific heat $C_v$ is displayed in Fig.~\ref{Fig:h0_energy_cv}\rev{A}"),
(r"along with a numerical estimate for the gap $\Delta = 0.22(1)J$ of the state obtained by fitting", r"\rev{and we estimate} the gap $\Delta = 0.22(1)J$ of the state \rev{by} fitting"),
# Fig. 3
(r"{Figures/heatmaps.png}", r"{Figures/Fig3_pd.pdf}"),
(r"\textbf{D)} Heatmap for the entropy density. Inset: entropy density as a function of the magnetic field $h$ for $T/J=0.005$.}",
 r"\rev{\textbf{D)} Plateaus in the $(h, T)$ plane. Shading marks where a plateau is established, i.e.\ $|m_z - m_{\rm p}| < \delta$ and $\chi_m < \chi_c$ at that and all lower temperatures; dark and light shading correspond to $(\delta, \chi_c) = (10^{-3}, 0.02)$ and $(10^{-2}, 0.05)$. Circles: liquid formation temperatures from the low temperature peak of $C_v$, with their spread over $D = 96$--$144$. The $m_z = 1/3$ plateau begins to form at our lowest temperature (triangle).}}"),
# finite-field text
(r"Figure ~\ref{Fig:HeatMaps} displays our full results and Fig. \ref{Fig:SpecificMags} shows entropies and heat capacity curves for two different field strengths.",
 r"Figure ~\ref{Fig:HeatMaps} displays our full results\rev{, including the regions of the $(h,T)$ plane in which each plateau is established (Fig.~\ref{Fig:HeatMaps}D),} and Fig. \ref{Fig:SpecificMags} \rev{quantifies the stability and entropy of the plateaus}."),
(r"Consistent with a large remaining entropy, we observe that a very shallow heat capacity peak heralds the formation of this plateau.",
 r"Consistent with a large remaining entropy, we observe that a very shallow heat capacity peak heralds the formation of this plateau. \rev{Within both plateaus the deviation $|m_z - m_{\rm p}|$ decays exponentially upon cooling (Fig.~\ref{Fig:SpecificMags}A), and the corresponding gap vanishes at the plateau edges (Fig.~\ref{Fig:SpecificMags}B), while the entropy is flat across each plateau at its residual value, $s_0 \approx \lambda/3$ and $s_0 \approx \frac{1}{6}\ln 2$ respectively (Fig.~\ref{Fig:SpecificMags}C).}"),
(r"The $m_{z} = 1/2$ plateau has a very large residual entropy, around double that of the $m_z = 0$ plateau.",
 r"The $m_{z} = 1/2$ plateau has a very large residual entropy, \rev{$s_0 \approx 0.116$, close to $\frac{1}{6}\ln 2$}."),
(r"requiring temperatures $T/J \leq 10^{-2}$ to form.",
 r"requiring temperatures $T/J \leq 10^{-2}$ to form\rev{, and in contrast to the $m_z = 0$ and $1/2$ plateaus it releases almost all of its entropy (Fig.~\ref{Fig:SpecificMags}C)}."),
# old Fig. 4 -> stability figure
(r"{Figures/Fig4_panels_v5_compressed.pdf}", r"{Figures/Fig4_stab.pdf}"),
(s[s.index(r"\caption{\textbf{A)} Specific heat versus temperature at the interface"):s.index(r"\label{Fig:SpecificMags}")],
 r"\caption{\rev{Stability and entropy of the plateaus ($D=96$). \textbf{A)} Deviation of the magnetization from its plateau value versus $\beta$ for $h/J = 0.1, 0.3$ ($m_z = 0$) and $h/J = 2.25, 2.45$ ($m_z = 1/2$); the shaded band marks the numerical noise floor. \textbf{B)} Gap $\Delta$ from fitting $|m_z - m_{\rm p}| \propto e^{-\Delta/T}$ above the noise floor, across the $m_z = 0$ (left) and $m_z = 1/2$ (right) plateaus. \textbf{C)} Entropy density at $T = 0.005J$ versus field; shading marks the plateaus and diamonds the loop corrected values for $D = 128$.}}" + "\n"),
(r"(see Fig. \ref{Fig:SpecificMags}A) leading to an asymmetric", r"(see \rev{Appendix}) leading to an asymmetric"),
(r"(red dotted line, Fig.~\ref{Fig:HeatMaps}(a))", r"(\rev{dashed} line, Fig.~\ref{Fig:HeatMaps}\rev{A})"),
(r"(red dotted line, Fig. \ref{Fig:HeatMaps})", r"(\rev{dashed} line, Fig. \ref{Fig:HeatMaps}\rev{A})"),
]
for a, b in R:
    assert a in s, 'MISSING: ' + a[:90]
    s = s.replace(a, b)
open(fn, 'w').write(s)
print('applied', len(R))

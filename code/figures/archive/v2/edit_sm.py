s = open('supplemental.tex').read()
G = r'\cite{ghosh2025simplexcrystalgroundstate}'
NEW_ACC = r"""
{\color{red}
\subsection*{Accuracy and convergence}
Our results are controlled by the Trotter step, the bond dimension $D$ and the order of the loop expansion. At high temperatures the energy density agrees with a third order high-temperature series expansion (HTSE)~\cite{pierre2024high}
\begin{equation}
        e = -\frac{9}{16}\beta + \frac{3}{16}\beta^{2} + \frac{27}{256}\beta^{3} + \mathcal{O}(\beta^{4}),
        \label{Eq:HTSE}
\end{equation}
while at low temperatures it is within $0.04\%$ of the $T=0$ CTMRG energy of Ref.~""" + G + r""" (Fig.~\ref{Fig:accuracy}A). Table~\ref{tab:conv} shows the convergence with $D$ at $T = 0.01J$: the energy changes by $7\times10^{-7}J$ ($h=0$) and $3\times10^{-6}J$ ($h=2.25J$) between $D = 128$ and $D = 144$, and the loop correction changes it by less than $10^{-6}J$. An independent six-site implementation using a first order Trotter decomposition with a four times larger step agrees to $\sim 10^{-6}J$ (Fig.~\ref{Fig:sixsite}A), so Trotter errors are negligible.

The quantity most sensitive to loop corrections is the residual entropy at $h=0$ (Fig.~\ref{Fig:accuracy}B). Applied to the dimer coverings of a $z$-regular graph, the Bethe (BP) approximation gives $\lambda_{\rm B} = \frac{1}{2}\ln\frac{(z-1)^{z-1}}{z^{z-2}}$ per vertex, exact on the Bethe lattice and a lower bound for regular bipartite graphs~\cite{schrijver1998counting, vontobel2013bethe}; for $z = 3$, $\lambda_{\rm B} = \frac{1}{2}\ln\frac{4}{3} = 0.14384$ versus $\lambda = 0.16153$ for the honeycomb lattice. Our BP entropy approaches $\lambda_{\rm B}/3$ and the loop corrected one approaches $\lambda/3$ with increasing $D$ (Table~\ref{tab:conv}). Further corrections can therefore only refine $s_0$ within this narrow interval: they shift the energies by less than $10^{-6}J$, while removing the degeneracy would require splittings of order $T \gtrsim 5\times10^{-3}J$. At $h = 2.25J$ the loop correction to the entropy is an order of magnitude smaller, indicating a locally rather than loop constrained degeneracy.

\begin{table}[h!]
\centering
\begin{tabular}{c|ccc|ccc}
 & \multicolumn{3}{c|}{$h=0$} & \multicolumn{3}{c}{$h=2.25J$}\\
$D$ & $e/J$ & $s_{\rm BP}$ & $s_{\rm LC}$ & $e/J$ & $s_{\rm BP}$ & $s_{\rm LC}$\\
\hline
64  & $-0.4986091$ & $0.0335$ & $0.0415$ & $-0.7150131$ & $0.1142$ & $0.1146$\\
96  & $-0.4986721$ & $0.0429$ & $0.0514$ & $-0.7150286$ & $0.1157$ & $0.1163$\\
128 & $-0.4986875$ & $0.0443$ & $0.0530$ & $-0.7150353$ & $0.1162$ & $0.1171$\\
144 & $-0.4986882$ & $0.0451$ & $0.0540$ & $-0.7150379$ & $0.1162$ & $0.1172$\\
\hline
ref. & $-0.4988872$~""" + G + r""" & $\lambda_{\rm B}/3 = 0.0479$ & $\lambda/3 = 0.0538$ & $-0.7143618$~""" + G + r""" & & \\
\end{tabular}
\caption{Loop corrected energy density and BP / loop corrected (LC) entropy at $T = 0.01J$ versus bond dimension.}
\label{tab:conv}
\end{table}

\begin{figure}[h!]
\centering
\includegraphics[width=0.85\textwidth]{Figures/S_accuracy.pdf}
\caption{\textbf{A)} Energy density at $h=0$ ($D=128$), BP and loop corrected, compared with the HTSE of Eq.~(\ref{Eq:HTSE}) and the $T=0$ CTMRG energy of Ref.~""" + G + r""" (dashed). \textbf{B)} Loop correction to the entropy density, $s_{\rm LC} - s_{\rm BP}$, at $h = 0$ and $h = 2.25J$ ($D = 128$).}
\label{Fig:accuracy}
\end{figure}
}
"""
NEW_GAPS = r"""
{\color{red}
\subsection*{Energy scales and the crystal selection temperature}
At $h = 0$ the $m_z = 0$ plateau ends at $h_{c1} = 0.43J$ in our $T=0$ calculation ($0.45J$ in Ref.~""" + G + r"""), giving the triplet gap $\Delta_t \approx 0.43J$. The gap $\Delta_s$ extracted from $C_v$ depends somewhat on the fitting window and prefactor (we find $0.15$--$0.25J$ for windows between $\beta J = 20$ and $90$ and $C_v \propto \beta^{p}e^{-\beta\Delta}$ with $p = 0,1,2$), but is always well below $\Delta_t$. Fig.~\ref{Fig:gaps}A shows why: the susceptibility, to which every excitation with $S \geq 1$ contributes, decays much faster than the heat capacity, so the lowest excitations are singlets. In the $m_z = 1/2$ plateau the ordering is reversed: the activation gap of $\chi_m$ vanishes at both plateau edges (Fig.~\ref{Fig:gaps}B) and the lowest excitations are magnetic.

Exact diagonalization of the 24-spin cluster formed by a $2\times2$ periodic honeycomb of simplices supports this picture: the lowest triplet lies $0.648J$ above the ground state, while at least 40 singlets lie below it, the lowest at $0.211J$. (The small cluster overestimates $\Delta_t$ and its winding loops of length four broaden the manifold, so we do not use it quantitatively.)

The crystal selection temperature $T^{*}$ is obtained from the loop corrected free energy $f = -\ln Z/(N\beta)$ as the crossing of $f$ with the energy $e_c$ of the simplex crystal of Ref.~""" + G + r""" (Fig.~2B of the main text). A linear fit for $T < 0.012J$ gives $T^{*} = 3.8\times10^{-3}J$ for $D = 128$ and $144$ ($4.2\times10^{-3}J$ for $D = 96$, and $4.5\times10^{-3}J$ with BP alone). The crystal's own thermal entropy can only lower its free energy slightly: to win already at $T = 0.005J$ it would need an entropy above $s_0 - (e - e_c)/T \approx 0.014$, a quarter of the full dimer entropy.

\begin{figure}[h!]
\centering
\includegraphics[width=0.85\textwidth]{Figures/S_gaps.pdf}
\caption{\textbf{A)} Heat capacity ($D = 128$) and susceptibility ($D = 96$) at $h = 0$ versus $\beta$, normalized at $\beta J = 25$, with $e^{-0.2\beta J}$ and $e^{-0.43\beta J}$ (dashed) for reference. \textbf{B)} Activation gap of $\chi_m$, from $\chi_m \propto e^{-\Delta_\chi \beta}$ for $40 \leq \beta J \leq 80$, across the $m_z = 1/2$ plateau (shaded).}
\label{Fig:gaps}
\end{figure}

\subsection*{Crossover features at fixed temperature}
Fig.~\ref{Fig:linecuts} shows $\chi_m$, $C_v$ and $s$ as a function of $h$ at $T = 0.005J$. Peaks in $\chi_m$ and $C_v$ and maxima of $s$ occur at the edges of the plateaus defined by $m_z$ (shaded), and inside the plateaus the entropy is flat at its residual value.
\begin{figure}[h!]
\centering
\includegraphics[width=0.55\textwidth]{Figures/S_linecuts.pdf}
\caption{Susceptibility, heat capacity and entropy versus field at $T = 0.005J$ ($D = 96$, BP). Shaded: plateaus defined by $m_z$. Dashed: $\lambda_{\rm B}/3$ and $\frac{1}{6}\ln 2$.}
\label{Fig:linecuts}
\end{figure}

\subsection*{Six-site unit cell and BP correlation length}
The six-site (18-spin) unit cell consists of the six triangles around a hexagon, as in Ref.~""" + G + r""", and can therefore represent the simplex crystals found there. Its energies agree with the two-site ones to $\sim 10^{-6}J$ (Fig.~\ref{Fig:sixsite}A). Both calculations start from the symmetric state $\rho^{\frac{1}{2}}(0) = \mathcal{I}$, which imaginary time evolution does not break, so this comparison shows the two-site cell introduces no bias but does not by itself exclude crystallization; this is why we compare free energies in the main text. Fig.~\ref{Fig:sixsite}B shows the BP correlation length (Eq.~(\ref{eq:AppendixCorrLength})) versus temperature: it saturates at low temperature and is insensitive to $D$ up to $196$.
\begin{figure}[h!]
\centering
\includegraphics[width=0.85\textwidth]{Figures/S_sixsite_xi.pdf}
\caption{\textbf{A)} Energy difference between six-site and two-site calculations at $D = 64$. \textbf{B)} BP correlation length versus temperature for $D = 96$ (solid) and $D = 196$ (dotted).}
\label{Fig:sixsite}
\end{figure}
}
"""
R = [
(r"\newcommand{\mainref}[1]{\textbf{#1}}", r"\newcommand{\mainref}[1]{\textbf{#1}}" + "\n" + r"\renewcommand{\thefigure}{S\arabic{figure}}"),
(r"such that their indices match the two virtual indices of dimension $\chi$.", r"such that their indices match the two virtual indices of dimension $D$."),
(r"condition the truncation down to a bond dimension $\chi$ following", r"condition the truncation down to a bond dimension $D$ following"),
(r"exact in the limit $\chi \rightarrow \infty$", r"exact in the limit $D \rightarrow \infty$"),
# insert accuracy section before CTMRG comparison
(r"\subsection*{Comparison with CTMRG results}", NEW_ACC + "\n" + r"\subsection*{Comparison with CTMRG results}"),
(r"In Fig.~\ref{Fig:CTMRGComparisons} we compare our $T=0.005J$ results obtained with $\chi=96$ with the CTMRG ones in Ref.~" + G + r" obtained with $D=12$.",
 r"In Fig.~\ref{Fig:CTMRGComparisons} we compare our $T=0.005J$ results obtained with $D=96$ with the CTMRG ones in Ref.~" + G + r" obtained with \rev{bond dimension $12$}."),
(r"In the right panel, we also show the absolute error $m_{\mathrm{CTMRG}}-m_{T=0.005}$ for the magnetization density $m_z$. ",
 r"\rev{In the right panel, we show the energy versus temperature for $h/J = 0, 2.25$ relative to the CTMRG value. At $h = 0$ our energy converges $2.0\times10^{-4}J$ above it, which sets the crystal selection temperature $T^{*}$ discussed in the main text. Near the $1/2$ plateau our energy is lower, by up to $0.35\%$ for $2.0 \lesssim h/J \lesssim 2.6$, far beyond our convergence errors. As the thermal energy can never lie below the ground state energy, the states of Ref.~" + G + r" cannot be ground states in this range, which explains why our $1/2$ plateau ($2.13 \leq h/J \leq 2.63$ in our $T=0$ calculation) is much wider than theirs ($2.22 \leq h/J \leq 2.26$).}"),
(r"\includegraphics[width=\textwidth]{Figures/ctmrg_comparisons_v2.pdf}", r"\includegraphics[width=0.85\textwidth]{Figures/S_ctmrg.pdf}"),
(s[s.index(r"\caption{\textbf{A)} Percentage relative error in the energy density at $T=0.005J$"):s.index(r"\label{Fig:CTMRGComparisons}")],
 r"\caption{\textbf{A)} Percentage relative error in the energy density at $T=0.005J$ measured through BP ($D=96$) with respect to the CTMRG ground state results \rev{of Ref.~" + G + r"; negative values mean our finite temperature energy is lower}. \textbf{B)} \rev{Loop corrected energy density relative to the CTMRG value versus temperature for $h/J=0, 2.25$ and $D = 96, 128$.}}" + "\n"),
# insert gaps / linecuts / sixsite before 1/3 section
(r"\subsection*{Gap estimate for the $m_z = 1/3$ plateau}", NEW_GAPS + "\n" + r"\subsection*{Gap estimate for the $m_z = 1/3$ plateau}"),
(r"Specifically, the inset on the left panel displays the estimate of the gap, which is approximately two and seven times smaller compared with the $1/2$ and $0$ gaps, respectively. ",
 r"\rev{Fitting $C_v \propto \beta^2 e^{-\beta\Delta}$ for $120 \leq \beta J \leq 195$ gives $\Delta \approx 0.04J$}, approximately two and \rev{five} times smaller compared with the $1/2$ and $0$ gaps, respectively. \rev{In contrast to the $0$ and $1/2$ plateaus, the entropy is almost fully released ($s = 2.3\times10^{-3}$ at $T = 0.005J$), so this plateau is not an extensively degenerate liquid.} "),
(r"\includegraphics[width=0.9\textwidth]{Figures/onethird_gap.pdf}", r"\includegraphics[width=0.85\textwidth]{Figures/S_onethird.pdf}"),
(r"\caption{Left: specific heat as a function of temperature for $h/J=1.83$ and $\chi =64,96$. Inset: gap estimate. Right: entropy as a function of temperature for $h/J=1.83$ and $\chi=64,96$. Inset: residual entropy.}",
 r"\caption{\rev{\textbf{A)}} specific heat as a function of temperature for $h/J=1.83$ and $D =64,96$. \rev{\textbf{B)}} entropy as a function of temperature for $h/J=1.83$ and $D=64,96$.}"),
(r"of the  $\chi^{2} \times \chi^{2}$ BP transfer matrix", r"of the  $D^{2} \times D^{2}$ BP transfer matrix"),
(r"\sum_{i = 1}^{\chi^{2}}\lambda_i \log \lambda_i", r"\sum_{i = 1}^{D^{2}}\lambda_i \log \lambda_i"),
(r"are the eigenvalues of the $\chi^{2} \times \chi^{2}$ matrix", r"are the eigenvalues of the $D^{2} \times D^{2}$ matrix"),
(r"Consequently, the local quantum many-body physics of the model can be mostly understood as a Husimi cactus of triangles of frustrated spins, justifying the BP approach.",
 r"Consequently, the local quantum many-body physics of the model can be mostly understood as a Husimi cactus of triangles of frustrated spins, justifying the BP approach. \rev{We stress that $\xi$ characterizes correlations transmitted through the BP environment: an equal-weight mixture of dimer coverings is a Coulomb phase with algebraic dimer correlations at long distances~\cite{henley2010coulomb}, which BP does not capture but which do not affect the thermodynamic quantities we report.}"),
]
miss = 0
for a, b in R:
    if a not in s: print('NOT FOUND:', a[:90]); miss += 1
    s = s.replace(a, b)
open('supplemental.tex', 'w').write(s)
print('applied', len(R) - miss, 'of', len(R))

s = open('supplemental.tex').read()
G = r'\cite{ghosh2025simplexcrystalgroundstate}'
R = [
(r"{Figures/S_accuracy.pdf}", r"{Figures/S_accuracy_v3.pdf}"),
(r"\includegraphics[width=0.85\textwidth]{Figures/S_accuracy_v3.pdf}", r"\includegraphics[width=0.5\textwidth]{Figures/S_accuracy_v3.pdf}"),
(r"\caption{\textbf{A)} Energy density at $h=0$ ($D=128$), BP and loop corrected, compared with the HTSE of Eq.~(\ref{Eq:HTSE}) and the $T=0$ CTMRG energy of Ref.~" + G + r" (dashed). \textbf{B)}",
 r"\caption{\textbf{A)} Energy density at $h=0$ ($D=128$), BP and loop corrected, compared with the HTSE of Eq.~(\ref{Eq:HTSE}) (dotted). \textbf{B)}"),
(r"{Figures/S_ctmrg.pdf}", r"{Figures/S_ctmrg_v3.pdf}"),
(r"\includegraphics[width=0.85\textwidth]{Figures/S_ctmrg_v3.pdf}", r"\includegraphics[width=0.5\textwidth]{Figures/S_ctmrg_v3.pdf}"),
(r"\rev{In the right panel, we show the energy versus temperature for $h/J = 0, 2.25$ relative to the CTMRG value. At $h = 0$ our energy converges $2.0\times10^{-4}J$ above it, which sets the crystal selection temperature $T^{*}$ discussed in the main text. Near the $1/2$ plateau our energy is lower, by up to $0.35\%$ for $2.0 \lesssim h/J \lesssim 2.6$, far beyond our convergence errors. As the thermal energy can never lie below the ground state energy, the states of Ref.~" + G + r" cannot be ground states in this range, which explains why our $1/2$ plateau ($2.13 \leq h/J \leq 2.63$ in our $T=0$ calculation) is much wider than theirs ($2.22 \leq h/J \leq 2.26$).}",
 r"\rev{At $h = 0$ our energy lies $2.0\times10^{-4}J$ above the CTMRG value. Near the $1/2$ plateau it is lower, by up to $0.35\%$ for $2.0 \lesssim h/J \lesssim 2.6$, which is much larger than our convergence errors (Table~\ref{tab:conv}). As the thermal energy is bounded below by the ground state energy, this indicates that states of lower energy than those reported in Ref.~" + G + r" exist in this range, consistent with our $1/2$ plateau ($2.13 \leq h/J \leq 2.63$ in our $T=0$ calculation) being wider than theirs ($2.22 \leq h/J \leq 2.26$).}"),
(r"\textbf{B)} \rev{Loop corrected energy density relative to the CTMRG value versus temperature for $h/J=0, 2.25$ and $D = 96, 128$.}}", r"}"),
(r"\subsection*{Energy scales and the crystal selection temperature}", r"\subsection*{Energy scales}"),
(s[s.index(r"The crystal selection temperature $T^{*}$ is obtained"):s.index(r"\begin{figure}[h!]", s.index(r"The crystal selection temperature $T^{*}$ is obtained"))],
 r"""Finally, Table~\ref{tab:lowT} lists the low temperature entropy and energy at $h = 0$ and $h = 2.25J$ from calculations extended down to $T = 2\times10^{-3}J$ (Fig.~2B of the main text). The decrease of the entropy between $T = 10^{-2}J$ and $2\times10^{-3}J$ shrinks rapidly with $D$, as expected for a truncation effect, while the energy changes by at most a few $10^{-6}J$ for $D = 128$.
\begin{table}[h!]
\centering
\begin{tabular}{c|cc|cc}
 & \multicolumn{2}{c|}{$h=0$} & \multicolumn{2}{c}{$h=2.25J$}\\
$D$ & $s(10^{-2}J) \to s(2\times10^{-3}J)$ & $\Delta e/J$ & $s(10^{-2}J) \to s(2\times10^{-3}J)$ & $\Delta e/J$ \\
\hline
64 & $0.0334 \to 0.0184$ & $-6.4\times10^{-5}$ & $0.1140 \to 0.1086$ & $-2.5\times10^{-5}$\\
96 & $0.0430 \to 0.0412$ & $-6.2\times10^{-6}$ & $0.1154 \to 0.1122$ & $-1.4\times10^{-5}$\\
128 & $0.0444 \to 0.0441$ & $-1.8\times10^{-6}$ & $0.1160 \to 0.1142$ & $-1.0\times10^{-5}$\\
\end{tabular}
\caption{BP entropy density and energy change between $T = 10^{-2}J$ and $T = 2\times10^{-3}J$.}
\label{tab:lowT}
\end{table}

"""),
(r"{Figures/S_gaps.pdf}", r"{Figures/S_gaps_v3.pdf}"),
(r"\includegraphics[width=0.85\textwidth]{Figures/S_gaps_v3.pdf}", r"\includegraphics[width=0.5\textwidth]{Figures/S_gaps_v3.pdf}"),
(r"with $e^{-0.2\beta J}$ and $e^{-0.43\beta J}$ (dashed) for reference.", r"with $e^{-0.2\beta J}$ and $e^{-0.43\beta J}$ (dotted) for reference."),
(r"{Figures/S_linecuts.pdf}", r"{Figures/S_linecuts_v3.pdf}"),
(r"\includegraphics[width=0.55\textwidth]{Figures/S_linecuts_v3.pdf}", r"\includegraphics[width=0.5\textwidth]{Figures/S_linecuts_v3.pdf}"),
(r"Dashed: $\lambda_{\rm B}/3$ and $\frac{1}{6}\ln 2$.}", r"Dotted: $\lambda_{\rm B}/3$ and $\frac{1}{6}\ln 2$.}"),
(r"{Figures/S_sixsite_xi.pdf}", r"{Figures/S_sixsite_xi_v3.pdf}"),
(r"\includegraphics[width=0.85\textwidth]{Figures/S_sixsite_xi_v3.pdf}", r"\includegraphics[width=0.5\textwidth]{Figures/S_sixsite_xi_v3.pdf}"),
(r"this is why we compare free energies in the main text.", r"this is why we rely on the entropy and its convergence with $D$ in the main text."),
(r"for $D = 96$ (solid) and $D = 196$ (dotted).}", r"for $D = 96$ (solid) and $D = 196$ (dashed).}"),
(r"{Figures/S_onethird.pdf}", r"{Figures/S_onethird_v3.pdf}"),
(r"\includegraphics[width=0.85\textwidth]{Figures/S_onethird_v3.pdf}", r"\includegraphics[width=0.5\textwidth]{Figures/S_onethird_v3.pdf}"),
]
for a, b in R:
    assert a in s, 'MISSING: ' + a[:90]
    s = s.replace(a, b)
open('supplemental.tex', 'w').write(s)
print('ok; T* left:', s.count('T^{*}'))

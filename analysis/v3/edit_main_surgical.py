"""Minimal edits to the submitted main text (main_nosupp_PRLv1.tex): finite-T claims, no ordering
down to the lowest temperature reached, D for bond dimension, triplet vs singlet gap.
Usage: python edit_main_surgical.py <TMIN latex, e.g. '2\\times10^{-3}'> <out.tex>"""
import sys
TMIN, out = sys.argv[1], sys.argv[2]
s = open('/mnt/home/jtindall/Documents/Ruby/FiniteT_Ruby_Lattice/resub/main_nosupp_PRLv1.tex').read()
G = r'\cite{ghosh2025simplexcrystalgroundstate}'
R = [
(r"\newcommand{\msc}[1]{\textcolor{darkgreen}{[MS: #1]}}",
 r"\newcommand{\msc}[1]{\textcolor{darkgreen}{[MS: #1]}}" + "\n" + r"\newcommand{\rev}[1]{{\color{black}{}#1}} % new or changed text in the revision"),
# abstract
(r"and show that, as the temperature of the system is lowered, it does not go through a phase transition to reach them: the heat capacity remains finite and continuous at all observed temperatures.",
 r"and show that, as the temperature of the system is lowered\rev{ to $T/J = " + TMIN + r"$}, it does not go through a phase transition to reach them\rev{: the residual entropy of these states is retained down to the lowest temperatures we reach}."),
# introduction
(r"Surprisingly, we find the system does not undergo a phase transition to form these stable magnetic phases, with the heat capacity remaining smooth and continuous at all temperatures.",
 r"Surprisingly, we find the system does not undergo a phase transition to form these stable magnetic phases\rev{ down to the lowest temperature we reach, $T/J = " + TMIN + r"$}."),
(r"($\chi \sim 200$)", r"($\rev{D} \sim 200$)"),
# model
(r"with no breaking of any lattice symmetries even down to temperatures as low as $T/J \sim 10^{-3}$. The finite degeneracy and crystalline nature of the ground states observed in Ref.~" + G + "  likely stemmed from the size of the unit cell used (one hexagonal ring) and the translationally-invariance broken initial states used to seed the algorithm.",
 r"\rev{and see no ordering down to the lowest temperature we reach, $T/J = " + TMIN + r"$. Our claims concern finite temperature: whether one of the crystalline states of Ref.~" + G + r" is selected out of this manifold at even lower temperatures is beyond the reach of our calculations.}"),
# methods
(r"with each tensor having six external indices (appropriate for a mixed state of three spins) and three virtual indices.",
 r"with each tensor having six external indices (appropriate for a mixed state of three spins) and three virtual indices\rev{ of dimension $D$}."),
(r"which has bond dimension $\chi = 1$", r"which has bond dimension $\rev{D} = 1$"),
# captions
(r"Each tensor possesses three virtual indices of dimension $\chi$ and six physical indices.", r"Each tensor possesses three virtual indices of dimension $\rev{D}$ and six physical indices."),
(r"with $\chi = 96$. At low", r"with $\rev{D} = 96$. At low"),
(r"for different values of the bond dimension $\chi$.", r"for different values of the bond dimension $\rev{D}$."),
(r"obtained through $\chi = 96$ and $\chi =12$ iTNS", r"obtained through $\rev{D} = 96$ and $\rev{D} =12$ iTNS"),
# zero field
(r"We cool the system from infinite temperature down to $T/J=10^{-2}$,", r"We cool the system from infinite temperature down to $T/J=\rev{" + TMIN + r"}$,"),
(r"for iTNS bond dimensions up to $\chi = 196$", r"for iTNS bond dimensions up to $\rev{D} = 196$"),
(r"around a bond dimension of $\chi \sim 100$.", r"around a bond dimension of $\rev{D} \sim 100$. \rev{This gap lies well below the triplet gap $\Delta_t \approx 0.43J$ which sets the width of the $m_z = 0$ plateau, so the lowest excitations out of the liquid are singlets.}"),
(r"Most strikingly, the specific heat curve stays continuous and finite at all temperatures and the low temperature peak is not diverging with increased bond dimension---one would expect the latter if the system were to go through a finite-temperature phase transition upon cooling down to the plateau. This result ties in with the understanding that the system reaches a disordered liquid state with non-zero residual entropy and which does not break the discrete symmetries of the hexagonal lattice.",
 r"\rev{The low temperature peak is converged in both position and height. An ordering transition, including one of Kosterlitz--Thouless type, would release the residual entropy, but between $T/J = 10^{-2}$ and $" + TMIN + r"$ the entropy at our largest bond dimension is constant to within ENTROPY_PERCENT (Fig.~\ref{Fig:h0_panels}C), so we observe no ordering down to these temperatures.}"),
(r"Thus, we conclude that the system preferentially forms the liquid state in the absence of any perturbations to the Hamiltonian $H$ in Eq. (\ref{eq:hamiltonian}).",
 r"Thus, we conclude that\rev{, down to the temperatures we reach,} the system preferentially forms the liquid state in the absence of any perturbations to the Hamiltonian $H$ in Eq. (\ref{eq:hamiltonian})."),
# conclusion
(r"as well as strong evidence for their extensive degeneracy.", r"as well as strong evidence for their extensive degeneracy\rev{ at finite temperature}."),
]
for a, b in R:
    assert a in s, 'MISSING: ' + a[:90]
    s = s.replace(a, b)
s = s.replace('{old/Figures/', '{Figures/')
open(out, 'w').write(s)
print('applied', len(R))

==========================================================================
Theory in brief
==========================================================================

This page states what IMP.bff computes for six tasks. Each section gives the
definition, the formula as the code computes it, the symbols with their units,
the function or class to call, and the defaults.

Lengths are in Å, times in ns and rate constants in 1/ns, unless another unit
is given.

.. contents::
   :local:
   :depth: 1

Accessible volumes
==================

An accessible volume (AV) is the set of positions that a dye on a flexible
linker can reach around its attachment atom
:cite:`sindbert2011accurate,kalinin2012toolkit`. The dye is a sphere, the
linker is a flexible tube and the atoms of the structure are hard spheres. You
get a grid of points. Each point :math:`\mathbf{v}` has a weight
:math:`\rho(\mathbf{v})`.

.. rubric:: Grid and obstacles

The grid is cubic with the spacing :math:`g` (Å). Atom :math:`i` is a sphere
at :math:`\mathbf{x}_i` with the radius :math:`r_i` (Å). The attachment atom
at :math:`\mathbf{x}_0` is no obstacle. Radii that are read from the IMP
particles are multiplied by the obstacle radius scale :math:`s`. Radii that
you pass as an array are used as given.

.. rubric:: Linker

A grid point is free for the linker if no atom is closer than its radius plus
half the linker width :math:`w` (Å, a diameter):

.. math::

   |\mathbf{v} - \mathbf{x}_i| \ge r_i + \frac{w}{2} \quad \text{for every atom } i

Grid points closer to the attachment atom than the allowed sphere radius
:math:`r_\mathrm{a}` (Å) are free, whatever atoms are near.

The linker path length :math:`\ell(\mathbf{v})` (Å) is the length of the
shortest path from the attachment atom to :math:`\mathbf{v}` over free grid
points. A path is a chain of steps between neighbouring grid points. The
``"fast"`` search uses 74 neighbours per point: the steps whose squared length
is 1, 2, 3, 5 or 6 grid spacings squared. The ``"fps"`` search uses the 342
neighbours of a cube of 7 × 7 × 7 points. The first step out of the allowed
sphere may reach up to 3 grid points along each axis.

A grid point is reached if :math:`\ell(\mathbf{v}) < L`, with the linker
length :math:`L` (Å).

.. rubric:: Dye: AV1 and AV3

A dye sphere of the radius :math:`R` (Å) fits at :math:`\mathbf{v}` if

.. math::

   |\mathbf{v} - \mathbf{x}_i| \ge r_i + R \quad \text{for every atom } i

An AV1 has one dye radius :math:`R_1`:

.. math::

   \rho(\mathbf{v}) =
   \begin{cases}
   1 & \text{if } \ell(\mathbf{v}) < L \text{ and } R_1 \text{ fits} \\
   0 & \text{otherwise}
   \end{cases}

An AV3 has three dye radii :math:`R_1, R_2, R_3`. The weight is the fraction
of the radii that fit:

.. math::

   \rho(\mathbf{v}) =
   \begin{cases}
   k(\mathbf{v}) / 3 & \text{if } \ell(\mathbf{v}) < L \\
   0 & \text{otherwise}
   \end{cases}

:math:`k(\mathbf{v})` is the number of the three radii that fit at
:math:`\mathbf{v}`. The weights are 0, 1/3, 2/3 or 1.

.. rubric:: Contact volume (ACV)

An accessible contact volume gives the points near the surface a set share
:math:`f` of the total weight, for a dye that sticks to the surface
:cite:`steffen2016atomistic`. A reached point is a contact point if a grid
point within :math:`d = \lfloor t / g \rfloor` grid spacings of it lies inside
an atom sphere that is enlarged by the dye radius :math:`R_1`. :math:`t` is
the contact volume thickness (Å). It counts in whole grid spacings. The
weights become

.. math::

   \rho'(\mathbf{v}) =
   \begin{cases}
   \rho(\mathbf{v}) \, \dfrac{f}{\sum_{\mathrm{contact}} \rho} &
   \text{contact points} \\[2ex]
   \rho(\mathbf{v}) \, \dfrac{1 - f}{\sum_{\mathrm{free}} \rho} &
   \text{all other points}
   \end{cases}

The weights then sum to 1, and the contact points carry the trapped fraction
:math:`f`. The weighting is applied if :math:`t > 0`, :math:`0 \le f < 1` and
both groups have points. In all other cases the weights stay as they are.

.. rubric:: Functions and defaults

``get_av`` takes the atoms as an array, ``get_av_from_pdb`` and
``get_av_from_structure`` take a PDB file. ``get_av_lattice`` has the
arguments ``contact_volume_thickness`` and ``contact_volume_trapped_fraction``
in addition. All return a ``ProbeAccessibleVolume``.
``get_linker_path_lengths`` returns :math:`\ell`.

.. list-table::
   :header-rows: 1
   :widths: 34 46 20

   * - Quantity
     - Constant or argument
     - Default
   * - Linker length :math:`L`
     - ``AV_DEFAULT_LINKER_LENGTH``
     - 20.0 Å
   * - Linker width :math:`w`
     - ``AV_DEFAULT_LINKER_WIDTH``
     - 4.5 Å
   * - Dye radius of an AV1, :math:`R_1`
     - ``AV_DEFAULT_RADIUS1``
     - 3.5 Å
   * - Dye radii of an AV3, :math:`R_1, R_2, R_3`
     - ``AV_DEFAULT_AV3_RADIUS1``, ``AV_DEFAULT_AV3_RADIUS2``,
       ``AV_DEFAULT_AV3_RADIUS3``
     - 5.0, 4.5, 1.5 Å
   * - Grid spacing :math:`g`
     - ``AV_DEFAULT_SIMULATION_GRID_RESOLUTION``
     - 0.9 Å
   * - Allowed sphere radius :math:`r_\mathrm{a}`
     - ``AV_DEFAULT_ALLOWED_SPHERE`` (``AV_DEFAULT_LINKER_INITIAL_SPHERE``
       0.5 times the linker width)
     - 2.25 Å
   * - Obstacle radius scale :math:`s`
     - ``AV_DEFAULT_RADIUS_SCALE``
     - 0.84
   * - Path search
     - ``AV_DEFAULT_LINK_SEARCH`` (``AV_SEARCH_STENCIL_FAST`` 74 neighbours,
       ``AV_SEARCH_STENCIL_FPS`` 342 neighbours)
     - ``"fast"``
   * - Reach of the first step
     - ``AV_DEFAULT_LINK_SEARCH_NODES``
     - 3 grid points
   * - Contact volume thickness :math:`t`
     - ``contact_volume_thickness``
     - 0.0 Å (off)
   * - Trapped fraction :math:`f`
     - ``contact_volume_trapped_fraction``
     - -1.0 (off)

Distances between two volumes
=============================

Two volumes do not give one distance. They give a distribution of distances.
The donor volume has the points :math:`\mathbf{x}_i` with the weights
:math:`\rho_i`, the acceptor volume has the points :math:`\mathbf{y}_j` with
the weights :math:`\rho'_j`. Every pair has the distance
:math:`R_{ij} = |\mathbf{x}_i - \mathbf{y}_j|` (Å) and the weight
:math:`\rho_i \rho'_j`. The measures below reduce this distribution to one
number :cite:`kalinin2012toolkit`.

.. rubric:: Measures

The distance between the mean positions:

.. math::

   R_\mathrm{mp} = \left| \frac{\sum_i \rho_i \mathbf{x}_i}{\sum_i \rho_i}
   - \frac{\sum_j \rho'_j \mathbf{y}_j}{\sum_j \rho'_j} \right|

The mean distance:

.. math::

   \langle R_{DA} \rangle =
   \frac{\sum_{ij} \rho_i \rho'_j R_{ij}}{\sum_{ij} \rho_i \rho'_j}

The mean FRET efficiency, with the Förster radius :math:`R_0` (Å):

.. math::

   \langle E \rangle =
   \frac{\sum_{ij} \rho_i \rho'_j E(R_{ij})}{\sum_{ij} \rho_i \rho'_j},
   \qquad
   E(R) = \frac{1}{1 + (R / R_0)^6}

The FRET-averaged distance is the distance that has the mean efficiency:

.. math::

   \langle R_{DA} \rangle_E = R_0 \left( \frac{1}{\langle E \rangle} - 1 \right)^{1/6}

It is 0 if :math:`\langle E \rangle \ge 1` and infinite if
:math:`\langle E \rangle \le 0`.

The width of the distance distribution:

.. math::

   \sigma_{DA} = \sqrt{\langle R_{DA}^2 \rangle - \langle R_{DA} \rangle^2}

The distribution :math:`p(R_{DA})` is the histogram of the :math:`R_{ij}` with
the weights :math:`\rho_i \rho'_j`.

:math:`E(R)` changes its curvature at :math:`R = (5/7)^{1/6} R_0 \approx 0.945\,R_0`.
For a distribution above this distance :math:`\langle R_{DA} \rangle_E` is
shorter than :math:`\langle R_{DA} \rangle`. For a distribution below it,
:math:`\langle R_{DA} \rangle_E` is longer.

.. rubric:: How the sums are computed

The sums over all pairs are estimated from :math:`n` random pairs. Each pair
takes one donor point and one acceptor point, every point with the same
probability, and enters with the weight :math:`\rho_i \rho'_j`. The default
is ``N_DISTANCE_SAMPLES`` = 50000 pairs. ``ProbeNetworkRestraint`` computes
the same averages by a quadrature over the two grids (``distance="quad"``, the
default) or from 50000 random pairs (``distance="mc"``).

.. rubric:: Functions

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Function
     - Returns
   * - ``distance_between_mean_positions``
     - :math:`R_\mathrm{mp}`
   * - ``states_average_distance``
     - :math:`\langle R_{DA} \rangle`
   * - ``states_mean_fret_distance``
     - :math:`\langle R_{DA} \rangle_E`
   * - ``standard_deviation_of_distances``
     - :math:`\sigma_{DA}`
   * - ``av_pair_statistics``
     - :math:`R_\mathrm{mp}`, :math:`\langle R_{DA} \rangle`,
       :math:`\langle R_{DA} \rangle_E` and :math:`\sigma_{DA}` in one call
   * - ``model_distance``
     - the measure named by ``"Rmp"``, ``"RDAMean"`` or ``"RDAMeanE"``
   * - ``histogram_rda``
     - :math:`p(R_{DA})`
   * - ``average_distance``, ``mean_fret_distance``,
       ``distance_sample_statistics``
     - the same measures from distance samples that you pass

The default Förster radius of these functions is 52.0 Å.

.. rubric:: Conversions

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Function
     - Formula
   * - ``fret_efficiency``
     - :math:`E = 1 / (1 + (R / R_0)^6)`
   * - ``distance_from_fret_efficiency``
     - :math:`R = R_0 (1/E - 1)^{1/6}`
   * - ``gaussian_rmp_to_rda_mean``
     - :math:`\langle R_{DA} \rangle = R_\mathrm{mp} + \sigma^2 / R_\mathrm{mp}`
       for two clouds whose distance vector has a normal distribution of the
       width :math:`\sigma` (Å) per coordinate. The result is 0 for
       :math:`R_\mathrm{mp} \le 0`.
   * - ``fit_transfer_polynomial``
     - The coefficients of a polynomial that gives
       :math:`\langle R_{DA} \rangle` or :math:`\langle R_{DA} \rangle_E`
       from :math:`R_\mathrm{mp}` for one pair of volumes. The acceptor volume
       is moved along the line between the mean positions to 7 distances,
       from :math:`-\min(R_\mathrm{mp} - 5, 15)` to +20 Å. The defaults are
       degree 3 and 10000 pairs. The highest power comes first.
   * - ``polynomial_transfer``
     - The value of such a polynomial at :math:`R_\mathrm{mp}`.
   * - ``rmp_from_model_distance``
     - The :math:`R_\mathrm{mp}` at which the two volumes give a wanted
       :math:`\langle R_{DA} \rangle` or :math:`\langle R_{DA} \rangle_E`.

Orientation factor
==================

.. rubric:: Definition

The orientation factor of a donor and an acceptor dipole is

.. math::

   \kappa^2 = \left( \hat{\mu}_D \cdot \hat{\mu}_A
   - 3 (\hat{\mu}_D \cdot \hat{n}) (\hat{\mu}_A \cdot \hat{n}) \right)^2

:math:`\hat{\mu}_D` and :math:`\hat{\mu}_A` are the unit vectors of the two
transition dipoles and :math:`\hat{n}` is the unit vector from one dye to the
other. :math:`\kappa^2` is between 0 and 4. ``dipole_kappa_distance`` returns
the distance and :math:`\kappa` of two dipoles, ``kappa2_dipole_matrix``
returns :math:`\kappa^2` for all pairs of two sets of dipoles.

The Förster radius :math:`R_0` (Å) is given for :math:`\kappa^2 = 2/3`. The
rate constant of the transfer and the efficiency of one pair are then

.. math::

   k_{RET} = \frac{1}{\tau_0} \, \frac{3}{2} \kappa^2
   \left( \frac{R_0}{R_{DA}} \right)^6,
   \qquad
   E = \frac{1}{1 + \dfrac{2/3}{\kappa^2} \left( \dfrac{R_{DA}}{R_0} \right)^6}

with the donor lifetime without acceptor :math:`\tau_0` (ns).
``fret_pair_efficiency_matrices`` computes :math:`E` and
:math:`k_{RET} \tau_0`. A pair with :math:`\kappa^2 = 0` at a distance above 0 has :math:`E = 0`.

.. rubric:: Isotropic average

Two dipoles that take all orientations during the donor lifetime have the mean
:math:`\langle \kappa^2 \rangle = 2/3`. ``kappa2_isotropic`` returns this
number.

Two dipoles with random orientations that do not move have a distribution of
:math:`\kappa^2` :cite:`vandermeer2002kappa,loura2012simple`:

.. math::

   p(\kappa^2) =
   \begin{cases}
   \dfrac{1}{2 \sqrt{3 \kappa^2}} \ln \left( 2 + \sqrt{3} \right) &
   0 \le \kappa^2 \le 1 \\[2ex]
   \dfrac{1}{2 \sqrt{3 \kappa^2}}
   \ln \dfrac{2 + \sqrt{3}}{\sqrt{\kappa^2} + \sqrt{\kappa^2 - 1}} &
   1 < \kappa^2 \le 4 \\[2ex]
   0 & \text{otherwise}
   \end{cases}

``isotropic_kappa2_density`` returns :math:`p(\kappa^2)`. Its mean is 2/3.

.. rubric:: Static and dynamic averaging

A set of donor states and a set of acceptor states give the pairs
:math:`(i, j)` with the distance :math:`R_{ij}`, the orientation factor
:math:`\kappa^2_{ij}` and the weight :math:`w_{ij} = w_i w_j`. The weights of
each set sum to 1. With
:math:`k_{ij} = \tfrac{3}{2} \kappa^2_{ij} (R_0 / R_{ij})^6`, the transfer
rate constant in units of :math:`1/\tau_0`, ``fret_efficiency_regimes``
returns three limits:

.. list-table::
   :header-rows: 1
   :widths: 18 42 40

   * - Name
     - Formula
     - The dyes
   * - ``static_efficiency``
     - :math:`E = \sum_{ij} w_{ij} \dfrac{k_{ij}}{1 + k_{ij}}`
     - do not move during the donor lifetime
   * - ``dynamic``
     - :math:`E = \sum_{ij} w_{ij} \dfrac{\bar{k}_{ij}}{1 + \bar{k}_{ij}}`,
       :math:`\bar{k}_{ij} = \tfrac{3}{2} \langle \kappa^2 \rangle (R_0 / R_{ij})^6`,
       :math:`\langle \kappa^2 \rangle = \sum_{ij} w_{ij} \kappa^2_{ij}`
     - rotate fast, their positions do not change
   * - ``dynamic_plus``
     - :math:`E = \dfrac{\langle k \rangle}{1 + \langle k \rangle}`,
       :math:`\langle k \rangle = \sum_{ij} w_{ij} k_{ij}`
     - rotate and change their positions fast

``fret_efficiency_exact_kinetic`` is for states that exchange at a finite
rate. :math:`P` is the matrix of the transition probabilities over the time
step :math:`\Delta t` (ns), :math:`k_i` the transfer rate constant of state
:math:`i` and :math:`w` the equilibrium populations. The function solves

.. math::

   \left( \frac{1}{\tau_0} I + \mathrm{diag}(k) - \frac{P - I}{\Delta t} \right)^{T} G = w,
   \qquad
   E = \sum_i k_i G_i

.. rubric:: Wobbling dyes

A dye that wobbles around a fixed axis is described by its order parameter
:math:`S = \langle P_2(\cos \theta) \rangle`, with
:math:`P_2(x) = (3 x^2 - 1)/2` and the angle :math:`\theta` between the dipole
and the axis. :math:`S = 0` is free rotation and :math:`S = 1` a fixed dipole.
The residual anisotropy :math:`r_\infty` and the fundamental anisotropy
:math:`r_0` of the dye give :math:`S^2 = r_\infty / r_0`.

For a donor and an acceptor with the order parameters :math:`S_D` and
:math:`S_A`, ``wobbling_kappa2`` returns the average of :math:`\kappa^2` over
the fast wobbling :cite:`dale1979orientational,sindbert2011accurate`:

.. math::

   \kappa^2 = \frac{2}{3} \Big[ & 1 + S_D P_2(\cos\beta_1) + S_A P_2(\cos\beta_2) \\
   & + S_D S_A \big( P_2(\cos\delta) + 6 P_2(\cos\beta_1) P_2(\cos\beta_2)
   + 1 + 2 P_2(\cos\beta_1) + 2 P_2(\cos\beta_2)
   - 9 \cos\beta_1 \cos\beta_2 \cos\delta \big) \Big]

:math:`\delta` (rad) is the angle between the two axes. :math:`\beta_1` and
:math:`\beta_2` (rad) are the angles between each axis and the line that joins
the dyes. The result is 2/3 for :math:`S_D = S_A = 0`.

The order parameter of the angle between the axes follows from the residual
anisotropy :math:`r_{\infty,AD}` of the acceptor emission after transfer
:cite:`sindbert2011accurate`. ``s2_delta_from_anisotropy`` returns

.. math::

   S_\delta = \frac{r_{\infty,AD}}{r_0 \, S_D \, S_A},
   \qquad
   \delta = \arccos \sqrt{\frac{2 S_\delta + 1}{3}}

The default of :math:`r_0` is 0.38.

.. rubric:: Distributions

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Function
     - Returns
   * - ``wobbling_kappa2_distribution``
     - the distribution of the wobbling average for axes with random
       orientations
   * - ``wobbling_kappa2_distribution_delta``
     - the same for a fixed angle :math:`\delta` between the axes
   * - ``sample_kappa2_diffusion_with_traps``
     - the distribution for dyes that are free for a part of the time and
       trapped for the rest, for a measured efficiency
   * - ``simulate_time_averaged_kappa2``
     - the distribution of :math:`\kappa^2` averaged over a time window for
       two dyes that rotate freely with given rotational diffusion
       coefficients
   * - ``kappa2_distance_ratio_transform``
     - the distribution of the distance ratio
       :math:`R_\mathrm{app} / R_{DA} = (\langle \kappa^2 \rangle / \kappa^2)^{1/6}`
       for a distribution of :math:`\kappa^2`

Quenching by amino acids
========================

Some amino acids quench a dye by electron transfer when the dye touches them.
The dye diffuses in its accessible volume and visits the quenchers. The
fluorescence lifetime and the quantum yield then depend on the labeling site
:cite:`peulen2017`. IMP.bff has two models for this: a walk of single dyes and
a diffusion equation on the grid.

.. rubric:: Walk of single dyes

``QuenchedDonorDecay`` moves a dye over the grid of the accessible volume and
follows single excitations.

Each residue :math:`j` has a quenching rate constant :math:`k_{Q,j}` (1/ns), a
quenching radius :math:`R_{Q,j}` (Å) around the centre :math:`\mathbf{c}_j` of
its quenching atoms, and a slow factor :math:`m_j` between 0 and 1. The slow
factor acts within the radius :math:`R_\mathrm{s}` (Å) around the Cβ atom
:math:`\mathbf{s}_j` of the residue (the Cα atom if there is no Cβ). The
radii count in whole grid spacings. These values make two maps on the grid:

.. math::

   k_Q(\mathbf{v}) = \sum_{j:\ |\mathbf{v} - \mathbf{c}_j| < R_{Q,j}} k_{Q,j},
   \qquad
   m(\mathbf{v}) = \prod_{j:\ |\mathbf{v} - \mathbf{s}_j| < R_\mathrm{s}} m_j

In every time step :math:`\Delta t` (ns) each coordinate of the dye changes by
a random number with a normal distribution of the variance

.. math::

   \sigma^2 = 2 \, D \, m(\mathbf{v}) \, \Delta t

:math:`D` (Å²/ns) is the diffusion coefficient of the free dye. A step that
ends outside the accessible volume is not taken. The dye then stays where it
is for this time step.

An excitation starts at a random time of the walk. It gets the delay
:math:`t = -\tau_0 \ln(1 - u)` with a random number :math:`u` between 0 and 1
and the lifetime of the unquenched dye :math:`\tau_0` (ns). In each time step
up to :math:`t` the dye is quenched with the probability
:math:`k_Q(\mathbf{v}) \Delta t`. An excitation that is not quenched emits a
photon at the delay :math:`t`.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Method
     - Returns
   * - ``get_quantum_yield``
     - the number of emitted photons divided by the number of excitations.
       This is the quantum yield relative to the unquenched dye.
   * - ``get_fluorescence_lifetime``
     - the mean delay of the emitted photons (ns)
   * - ``decay_histogram``
     - the histogram of the delays of the emitted photons
   * - ``lifetime_spectrum``
     - amplitudes and lifetimes :math:`1 / (1/\tau_0 + k_Q)` of the positions
       along the walk, as if the dye did not move during its lifetime

The table of the residues is the argument ``quenching_table``. An empty table
means that no residue quenches or slows the dye. ``amino_acid_quenching_defaults``
returns the table that IMP.bff ships. It takes its rate constants and contact
distances from ``pet_quenching_reference`` and adds the dye radius to each
contact distance. A residue without a radius of its own uses
``critical_distance``.

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * - Quantity
     - Argument
     - Default
   * - Lifetime of the unquenched dye :math:`\tau_0`
     - ``tau0``
     - 4.0 ns
   * - Quenching radius for residues without their own
     - ``critical_distance``
     - 7.0 Å
   * - Radius of the slow factor :math:`R_\mathrm{s}`
     - ``slow_radius``
     - 10.0 Å
   * - Diffusion coefficient :math:`D`
     - ``diffusion_coefficient``
     - 40.0 Å²/ns
   * - Time step :math:`\Delta t`
     - ``t_step``
     - 0.004 ns
   * - Length of the walk
     - ``t_max``
     - 10000 ns
   * - Number of excitations
     - ``n_photons``
     - 100000

The defaults are starting values. For Alexa488
on proteins the reference reports the quenchers Met, Trp, Tyr and His, a
quenching rate constant of 2.0 1/ns, a diffusion coefficient of about
10 Å²/ns and a diffusion that is about 10 times slower close to the surface
:cite:`peulen2017`. Set the values for your dye.

.. rubric:: Diffusion equation on the grid

``DynamicAccessibleVolume`` follows the probability :math:`p(\mathbf{v}, t)` of
an excited dye instead of single dyes:

.. math::

   \frac{\partial p}{\partial t} = \nabla \cdot \left( D(\mathbf{v}) \nabla p \right)
   - k(\mathbf{v}) \, p

The diffusion coefficient is reduced by the slow factor :math:`m` once for
every atom that is closer than the contact distance :math:`d_\mathrm{c}` (Å):

.. math::

   D(\mathbf{v}) = D_0 \, m^{\,n(\mathbf{v})},
   \qquad
   n(\mathbf{v}) = \text{number of atoms with } |\mathbf{v} - \mathbf{x}_a| < d_\mathrm{c}

The rate map adds the quenching by every quenching atom :math:`a` to the decay
of the unquenched dye:

.. math::

   k(\mathbf{v}) = \frac{1}{\tau_0} + \sum_a k_{Q,a}
   \exp \left( - \frac{|\mathbf{v} - \mathbf{x}_a| - R_\mathrm{dye}}{r_{C,a}} \right)

:math:`k_{Q,a}` (1/ns) is the rate constant at contact, :math:`R_\mathrm{dye}`
(Å) the dye radius and :math:`r_{C,a}` (Å) the length over which the electron
transfer falls off. ``update_quenching_map`` builds this map and
``update_fret_map`` adds a map of transfer rate constants to an acceptor
volume.

``donor_decay`` starts from the equilibrium distribution and returns the
fraction of the dyes that are still excited:

.. math::

   F(t) = \sum_{\mathbf{v}} p(\mathbf{v}, t)

The time step is half of the stability limit
:math:`1 / (6 D_\mathrm{max} / g^2)` if you give none. ``GridLifetime``
holds the mean lifetimes of such a model: :math:`\tau_x = \int F \, dt`,
:math:`\tau_F = \int t F \, dt / \tau_x` and the relative quantum yield
:math:`\tau_x / \tau_0`.

The argument ``flux_form`` sets how the diffusion term is written on the grid
where :math:`D` changes. With ``"smoluchowski"`` the equilibrium distribution
is uniform over the volume. With ``"ito"`` it is proportional to
:math:`1 / D`, so the dye spends more time where it is slow.

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * - Quantity
     - Argument
     - Default
   * - Lifetime of the unquenched dye :math:`\tau_0`
     - ``tau0``
     - 4.0 ns
   * - Dye radius :math:`R_\mathrm{dye}`
     - ``probe_radius``
     - 3.5 Å (``AV_DEFAULT_RADIUS1``)
   * - Diffusion coefficient of the free dye :math:`D_0`
     - ``free_diffusion``
     - 8.0 Å²/ns
   * - Contact distance :math:`d_\mathrm{c}`
     - ``contact_distance``
     - 6.5 Å
   * - Slow factor per atom in contact :math:`m`
     - ``slow_factor``
     - 0.985
   * - Form of the diffusion term
     - ``flux_form``
     - ``"smoluchowski"``

Fluorescence decay convolution
==============================

``TCSPCDecay`` computes the counts that a TCSPC histogram
:cite:`oconnor_time-correlated_2012` is expected to have. The model is a sum
of exponentials with the amplitudes :math:`a_i` and the lifetimes
:math:`\tau_i` (ns):

.. math::

   f(t) = \sum_i a_i \, e^{-t / \tau_i}

The histogram has :math:`N` channels of the width :math:`\Delta t` (ns).

.. rubric:: Instrument response and its shift

The measured instrument response :math:`r_j` is prepared in three steps. A
constant background is subtracted and the response is set to zero outside a
window, if you ask for it (``set_response_range``). The response is shifted by
:math:`t_\mathrm{s}` channels by linear interpolation. With
:math:`n = \lfloor t_\mathrm{s} \rfloor` and :math:`\varphi = t_\mathrm{s} - n`:

.. math::

   r'_j = (1 - \varphi) \, r_{j-n} + \varphi \, r_{j-n-1}

Values from outside the measured range are 0. A positive shift moves the
response to later channels. The shifted response is then scaled to the sum 1:

.. math::

   \rho_j = \frac{r'_j}{\sum_k r'_k}

.. rubric:: Convolution

A response is a histogram: its light is spread evenly over each channel. The
decay is collected over each channel, too. With :math:`v = \Delta t / \tau` and
:math:`q = e^{-v}`, the light of a response channel leaves the share :math:`s_0`
in its own channel and :math:`s_1 q^{k-1}` in the :math:`k`-th channel after it:

.. math::

   s_0 = \Delta t \, \frac{v - 1 + q}{v^2}, \qquad
   s_1 = \Delta t \left( \frac{1 - q}{v} \right)^2

This is the integral over both channels, exact for every lifetime. The
convolution is computed channel by channel, with :math:`b_0 = 0`:

.. math::

   c_k = s_1 \, b_k + s_0 \, \rho_k , \qquad b_{k+1} = q \, b_k + \rho_k

Light in the first channel of the response is taken to come at the start of
the window. It adds :math:`\rho_0 \, \tau (1 - q) \, q^k` to channel :math:`k`
instead. The model decay is the sum over the lifetimes:

.. math::

   F_k = \sum_i a_i \, c_k(\tau_i)

.. rubric:: Periodic excitation

A laser that fires with the period :math:`T` (ns) excites the sample before
the decay of the earlier pulses has ended. With ``set_convolution_mode("periodic")``, the default,
each exponential gets the decay that is left from all earlier pulses:

.. math::

   c_k^\mathrm{per} = c_k + q^k \, \frac{c(T)}{1 - e^{-T / \tau}}

:math:`c(T)` is what the light of the first period gives one period after the
start of the window. A window that is
longer than the period repeats the first period. The mode ``"single"`` leaves
this term out. ``set_timing`` sets :math:`\Delta t` and :math:`T`.

.. rubric:: Scatter, background, pile-up and scale

With :math:`S = \sum_k F_k`, the expected counts are

.. math::

   M_k = n_0 \, \lambda_k \left[ P_k \left( F_k + \gamma \, S \, \rho_k
   + \gamma_\mathrm{p} \, S \, \pi_k \right) + \frac{b \, S}{N} \right]

.. list-table::
   :header-rows: 1
   :widths: 14 56 30

   * - Symbol
     - Meaning
     - Set by
   * - :math:`\gamma`
     - scattered excitation light as a fraction of :math:`S`. It has the
       shape of the response.
     - port ``scatter``
   * - :math:`b`
     - constant background as a fraction of :math:`S`, spread evenly over the
       :math:`N` channels
     - port ``background``
   * - :math:`\gamma_\mathrm{p}`, :math:`\pi_k`
     - fraction and shape (sum 1) of a measured background decay
     - ``set_background_pattern``, port ``pattern``
   * - :math:`P_k`
     - pile-up factor, 1 without pile-up correction
     - ``set_pile_up``
   * - :math:`\lambda_k`
     - table of the relative channel widths (differential non-linearity),
       1 without table
     - ``set_linearization``
   * - :math:`n_0`
     - scale: the counts per unit of :math:`F`
     - port ``n0`` or ``set_autoscale``

Negative values of :math:`M_k` are set to 0.

With ``set_instrument_units("counts")`` the ports ``scatter`` and
``background`` hold counts instead of fractions. The scatter
:math:`s_\mathrm{c}` then enters as :math:`s_\mathrm{c} \, \rho_k` in the
place of :math:`\gamma S \rho_k`, and the background :math:`B` is added after
the scale. Without a background pattern:
:math:`M_k = \lambda_k \left[ n_0 P_k ( F_k + s_\mathrm{c} \rho_k ) + B \right]`.

With ``set_autoscale(True)`` the scale is the weighted least-squares factor
between the model before scaling, :math:`m_k`, and the data :math:`d_k` with
the errors :math:`\sigma_k`:

.. math::

   n_0 = \frac{\sum_k m_k \, (d_k - B) / \sigma_k^2}{\sum_k m_k^2 / \sigma_k^2}

The sums run over the channels of the scale range (``set_scale_range``) that
have :math:`d_k > 0` and a finite :math:`\sigma_k > 0`. :math:`B` is the
background in counts. It is 0 if the background is a fraction.

.. rubric:: Pile-up

A TCSPC detector counts at most one photon per excitation pulse. Later
photons of the same pulse are lost, so early channels are overrepresented.
The correction follows :cite:`coates_correction_1968`. It uses the measured
counts :math:`d_k`. The number of excitation pulses is

.. math::

   N_\mathrm{exc} = \left( T_\mathrm{meas} - N_\mathrm{det} \, t_\mathrm{dead} \right) f_\mathrm{rep},
   \qquad N_\mathrm{det} = \sum_k d_k

with the measurement time :math:`T_\mathrm{meas}` (s), the dead time
:math:`t_\mathrm{dead}` and the repetition rate :math:`f_\mathrm{rep} = 1/T`.
With :math:`C_k`, the photons counted up to channel :math:`k`:

.. math::

   p_k = \frac{d_k}{N_\mathrm{exc} - C_k},
   \qquad
   s_k = \frac{d_k}{-\ln(1 - p_k)},
   \qquad
   P_k = s_k \, \frac{N}{\sum_j s_j}

An empty channel has :math:`s_k = N_\mathrm{exc} - C_k`. The model keeps its
shape if :math:`N_\mathrm{exc} \le N_\mathrm{det}`. This is the case for the
default measurement time of 0 s. Set the measurement time and the dead time
with ``set_pile_up_parameters``. The default dead time is 85.0 ns.

.. rubric:: Channel averaging

A histogram channel collects the decay over its width. For exponentials the
convolution above has this average in closed form. Every other decay law is
averaged first. The node ``ChannelTimes`` writes the times at which the law is needed.
The node ``ChannelAverage`` returns for every channel :math:`k`

.. math::

   c_k = \frac{1}{\Delta t} \int_{(k-1) \Delta t}^{(k+1) \Delta t}
   f(t) \left( 1 - \left| \frac{t}{\Delta t} - k \right| \right) dt

with :math:`f(t) = 0` for :math:`t < 0`. With a period the law of the earlier
pulses is added. The default is 8 earlier pulses (``folded_periods``). The
node ``Convolution`` convolves the result with the response.

.. rubric:: VV and VH detectors

A VV detector and a VH detector see the decay :math:`f(t)` together with the
anisotropy :math:`r(t)` :cite:`koshioka1995time,schaffer1999identification`:

.. math::

   f_{VV}(t) = f(t) \left[ 1 + (2 - 3 l_1) \, r(t) \right],
   \qquad
   f_{VH}(t) = \frac{1}{G} \, f(t) \left[ 1 - (1 - 3 l_2) \, r(t) \right]

.. math::

   r(t) = r_0 \, \frac{\sum_j |b_j| \, e^{-t / \rho_j}}{\sum_j |b_j|}

.. list-table::
   :header-rows: 1
   :widths: 14 66 20

   * - Symbol
     - Meaning
     - Default
   * - :math:`G`
     - the sensitivity of the VV detector divided by the sensitivity of the
       VH detector
     - 1.0
   * - :math:`l_1`, :math:`l_2`
     - the fraction of the other polarisation that the objective mixes into
       the VV and into the VH detector
     - 0.0, 0.0
   * - :math:`r_0`
     - the fundamental anisotropy
     - 0.38
   * - :math:`b_j`, :math:`\rho_j`
     - amplitude and rotational correlation time (ns) of rotation :math:`j`
     - none

``PhotophysicsAnisotropySpectrumNode`` writes :math:`f_{VV}` and
:math:`f_{VH}` as sums of exponentials. The product of a lifetime
:math:`\tau_i` and a rotation :math:`\rho_j` is an exponential with the time
constant :math:`(1/\tau_i + 1/\rho_j)^{-1}`. ``TCSPCDecay`` convolves these
sums like every other decay.

The other way round, two measured decays :math:`VV` and :math:`VH` without
background and scatter give the anisotropy and the decay without polarisation:

.. math::

   r = \frac{VV - G \, VH}{(1 - 3 l_2) \, VV + (2 - 3 l_1) \, G \, VH},
   \qquad
   f = \frac{(2 - 3 l_1) \, G \, VH + (1 - 3 l_2) \, VV}{3 (1 - l_1 - l_2)}

``anisotropy_from_polarised`` and ``isotropic_from_polarised`` compute them
from the weights :math:`2 - 3 l_1` and :math:`-1 + 3 l_2` that
``anisotropy_weight`` returns.
For :math:`l_1 = l_2 = 0` the second formula is :math:`(VV + 2 G \, VH)/3`
(``magic_angle``).

Docking with FRET distances
===========================

A rigid-body docking moves the parts of an assembly until the distances of
the model agree with the measured distances and the parts do not overlap
:cite:`kalinin2012toolkit,dimura2020automated`.

.. rubric:: Agreement of one distance

A measurement :math:`i` has the distance :math:`R_{\mathrm{exp},i}` (Å) and
two errors, :math:`\Delta_{-,i}` and :math:`\Delta_{+,i}` (Å). The model has
the distance :math:`R_{\mathrm{model},i}` (Å). ``chi2_score`` returns

.. math::

   \chi^2_i = \left( \frac{R_{\mathrm{model},i} - R_{\mathrm{exp},i}}{\Delta_i} \right)^2,
   \qquad
   \Delta_i =
   \begin{cases}
   \Delta_{-,i} & \text{if } R_{\mathrm{model},i} < R_{\mathrm{exp},i} \\
   \Delta_{+,i} & \text{otherwise}
   \end{cases}

A measurement whose error on this side is 0 or negative adds nothing. The
model distance has no error of its own.

.. rubric:: Score

The score of the distances is half the sum of the :math:`\chi^2_i`. This is
the negative logarithm of the likelihood for normal errors:

.. math::

   S_\mathrm{FRET} = \frac{1}{2} \sum_i \chi^2_i

The overlap of atoms of different parts adds an excluded-volume term with the
weight ``ev_weight``. Its spring constant is :math:`2 / c^2` with the clash
tolerance :math:`c` (Å), so that an overlap of :math:`c` costs as much as one
unit of :math:`\chi^2`.

The screening of many structures reports the reduced value
:math:`\chi^2_r = \sum_i \chi^2_i / N` for the :math:`N` scored distances.

.. rubric:: Full volumes

With ``mean_position_restraint = False`` the accessible volumes are computed
again for every pose. ``ProbeNetworkRestraint`` takes the model distance of
each pair from the two volumes. The data name the measure: ``RDAMean`` is
:math:`\langle R_{DA} \rangle`, ``RDAMeanE`` is
:math:`\langle R_{DA} \rangle_E` and ``Rmp`` is :math:`R_\mathrm{mp}`. This
is the exact score. It costs one volume calculation per dye and pose.

.. rubric:: Mean-position mode

With ``mean_position_restraint = True`` the accessible volumes are computed
once. Each mean position then moves with the rigid part that carries its
attachment atom. ``ProbeAccessibleVolumeMeanDistanceRestraint`` scores the
distance between the two mean positions. For ``RDAMean`` and ``RDAMeanE`` a
``FRETDistanceConverter`` with the width ``sigma_da`` turns this distance into
the model distance. For ``Rmp`` it is used as it is.

The converter takes the two dyes as Gaussian clouds in three dimensions. With
the widths :math:`\sigma_D` and :math:`\sigma_A` of the clouds along one axis,
``sigma_da`` is :math:`\sigma = \sqrt{\sigma_D^2 + \sigma_A^2}`. The distance
between a point of one cloud and a point of the other has the density

.. math::

   p(r) \propto \frac{r}{R_\mathrm{mp}} \left[
   e^{-(r - R_\mathrm{mp})^2 / 2\sigma^2} - e^{-(r + R_\mathrm{mp})^2 / 2\sigma^2}
   \right]

The converter averages the distance and the transfer efficiency over this
density. For :math:`R_\mathrm{mp} \gg \sigma` the mean distance is
:math:`R_\mathrm{mp} + \sigma^2 / R_\mathrm{mp}`, the value of
``gaussian_rmp_to_rda_mean``.

This mode is fast. It does not see that a volume changes its shape when
another part comes close. Score the result again with full volumes.

In this mode large deviations count less. With the maximum force
:math:`F_\mathrm{max}` (``max_force``) and the deviation
:math:`a = |R_\mathrm{model} - R_\mathrm{exp}|`, ``chi2_score_capped`` returns

.. math::

   \chi^2_\mathrm{capped} =
   \begin{cases}
   (a / \Delta)^2 & a \le a_\mathrm{max} \\
   F_\mathrm{max} \left( a - \dfrac{a_\mathrm{max}}{2} \right) & a > a_\mathrm{max}
   \end{cases}
   \qquad
   a_\mathrm{max} = \frac{F_\mathrm{max} \, \Delta^2}{2}

``max_force = 0`` gives the plain :math:`\chi^2`.

A labeling position that is given as an atom or as a fixed point has no
volume. Its distances are plain distances for every measure.

.. rubric:: Defaults of ``DockingParameters``

.. list-table::
   :header-rows: 1
   :widths: 50 30 20

   * - Quantity
     - Member
     - Default
   * - Mean-position mode
     - ``mean_position_restraint``
     - on
   * - Width of the converter
     - ``sigma_da``
     - 6.0 Å
   * - Maximum force :math:`F_\mathrm{max}`
     - ``max_force``
     - 400.0
   * - Clash tolerance :math:`c`
     - ``clash_tolerance``
     - 1.0 Å
   * - Weight of the excluded-volume term
     - ``ev_weight``
     - 1.0
   * - Atom radii of the excluded-volume term
     - ``clash_radii_source``, ``clash_radii_scale``
     - ``"imp"``, 1.0

The default Förster radius of a distance is 52.0 Å.

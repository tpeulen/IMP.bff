==========================================================================
Single molecule spectroscopy
==========================================================================

The pages below give the background of burst analysis, FRET lines and the
simulation of single-molecule experiments. Bursts are found in photon files with
tttrlib, see its page on `burst search <https://fluorescence-tools.github.io/tttrlib/dev/burst-analysis.html>`__.

For bursts that are given as arrival times and channels, ``IMP.bff`` computes the
likelihood photon by photon: :code:`FRETNetworkModel` for a network of states and
:code:`FRETLandscapeModel` for diffusion on a free energy.

.. include:: ../../includes/big_toc_css.rst

|

.. toctree::
   :maxdepth: 2

   single_molecule_experiment_simulation
   single_molecule_burst_analysis
   single_molecule_fret_lines

|

==========================================================================
Photon data
==========================================================================

``IMP.bff`` does not read photon files. `tttrlib
<https://docs.peulen.xyz/tttrlib>`_ does, and its documentation covers what
earlier versions of this manual described here:

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - Task
     - Page of the tttrlib documentation
   * - Read, select, join and write photon streams
     - `Photon streams <https://fluorescence-tools.github.io/tttrlib/dev/tttr-core.html>`__
   * - Supported file types and conversion between them
     - `File formats <https://fluorescence-tools.github.io/tttrlib/dev/file-formats.html>`__
   * - Fit fluorescence decays
     - `Fitting fluorescence decays <https://fluorescence-tools.github.io/tttrlib/dev/fit-guide.html>`__
   * - Find bursts
     - `Burst search <https://fluorescence-tools.github.io/tttrlib/dev/burst-analysis.html>`__
   * - Correlate
     - `Correlation <https://fluorescence-tools.github.io/tttrlib/dev/fcs-correlation.html>`__
   * - Lifetime images and image correlation
     - `Images <https://fluorescence-tools.github.io/tttrlib/dev/clsm-flim-guide.html>`__

``tttrlib`` is installed with ``pip install tttrlib``. Its results are numpy
arrays, which is what the functions of ``IMP.bff`` take.

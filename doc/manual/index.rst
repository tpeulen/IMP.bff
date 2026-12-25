.. Places global toc into the sidebar

:globalsidebartoc: True

.. _tutorial_menu:


.. include:: ../includes/big_toc_css.rst
.. include:: ../tune_toc.rst

=================
User manual
=================

|

.. toctree::
   :maxdepth: 2
   :glob:

   quickstart_core
   concepts/index
   structure/index
   intensity/index
   fcs/index
   single-molecule/index
   imaging/index
   input_output/index

|

.. note:: **Photon files are read with tttrlib.**

   ``IMP.bff`` works on arrays: a decay, a correlation curve, the arrival times
   and channels of a burst, a list of localizations. Reading photon files and
   turning them into such arrays is the task of
   `tttrlib <https://docs.peulen.xyz/tttrlib>`_; see :doc:`input_output/index`.

|

.. note:: **Doctest Mode**

   The code-examples in the above tutorials are written in a
   *python-console* format. If you wish to easily execute these examples
   in **IPython**, use::

    %doctest_mode

   in the IPython-console. You can then simply copy and paste the examples
   directly into IPython without having to worry about removing the **>>>**
   manually.
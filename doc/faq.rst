.. _faq:

===========================
Frequently Asked Questions
===========================

What does the name mean?
------------------------
``IMP.bff`` is the Bayesian Fluorescence Framework (BFF) of the Integrative
Modeling Platform (IMP).

Do I need IMP?
--------------
Not for most of it. The package ``imp-bff`` holds the core and runs without
IMP; restraints, docking and the dynamics of attached dyes need the build inside
IMP. ``IMP.bff.get_build()`` says which one is installed. See
:doc:`install`.

A function named in the manual is missing. Why?
-----------------------------------------------
It belongs to the part that needs IMP, or its name changed. The
:doc:`release notes <whats_new>` list renamed functions.

How can I get help?
-------------------
Open an issue on `GitHub <https://github.com/fluorescence-tools/imp.bff/issues>`_.

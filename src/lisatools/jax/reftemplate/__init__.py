"""Opt-in JAX corrections with the existing FEW and PhenomTHM waveform owners."""

import jax

jax.config.update("jax_enable_x64", True)


def emri_heterodyned_template(waveform, **options):
    """Build the EMRI segment-table adapter using JAX corrections."""
    from ...sources.emri.reftemplate import emri_heterodyned_template as build

    return build(waveform, correction_backend="jax", **options)


def mbh_heterodyned_template(waveform, **options):
    """Build the MBHB sparse or native-Hermite adapter using JAX corrections."""
    from ...sources.bbh.reftemplate import mbh_heterodyned_template as build

    return build(waveform, correction_backend="jax", **options)


__all__ = ["emri_heterodyned_template", "mbh_heterodyned_template"]

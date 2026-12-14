"""Relighting tools: lighting presets, SH sky, precomputed radiance transfer.

Main API: render_lit (lit datasets), shading_maps (shading / basis maps), prt (sky
transfer and light visibility), sh (spherical harmonics); torch self-tests
check_light_geometry, check_principled, check_env_shading; CPU preview reports
glossy_report, chrome_report."""

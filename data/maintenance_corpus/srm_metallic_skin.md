# Structural Repair Manual — Metallic Fuselage Skin (DEMO / SYNTHETIC)

> DEMO CORPUS — NOT AIRWORTHINESS DATA. This document is original synthetic
> text written to exercise the retrieval pipeline. Part numbers, torque values
> and limits below are illustrative only and must never be used on a real
> aircraft. See docs/TDD.md §1.2.

## 51-10-00 Dents in Pressurized Fuselage Skin

A dent is a smooth depression in the skin with no break in the surface. Assess
every dent for depth, length, and proximity to a fastener row, frame, or
stringer. Sharp dents — those with a depth-to-diameter ratio greater than the
allowable in Table 51-1 — are treated as a potential crack origin and escalate
in severity.

### Severity classification

- Low: dent depth less than 0.040 in over a diameter greater than 1.0 in, clear
  of any fastener row, frame, or stringer by at least 0.75 in.
- Medium: dent depth 0.040 in to 0.100 in, or any dent within 0.75 in of a
  fastener row.
- High: dent depth greater than 0.100 in, any dent crossing a frame or stringer,
  or any dent with a visible crease or crack origin. High-severity dents on the
  pressurized skin require engineering disposition before further flight.

### Repair procedure (flush patch, high severity)

1. Remove paint and primer for 1.0 in around the damage with chemical stripper
   PR-2870 and inspect for cracks using fluorescent penetrant.
2. Trim the damaged area to a smooth oval; minimum corner radius 0.50 in.
3. Fabricate a flush patch from 2024-T3 clad sheet, gauge to match the parent
   skin, part number SKN-2024-T3-032 for 0.032 in skin.
4. Install with 1/8 in (NAS1097AD4) flush rivets at 4D pitch (0.50 in spacing),
   1D edge distance minimum.
5. Torque any associated nut plates to 20–25 in-lb. Hi-Lok collars HL70-6 are
   torqued to the collar break-off, not to a value.
6. Restore paint and corrosion protection per 51-20-00.

Reference parts: doubler DBL-2024-T3-040 (PN 51-1042), filler shim SHM-032
(PN 51-1043). Sealant: PR-1440 Class B between faying surfaces.

## 51-10-10 Scratches and Gouges

A scratch removes material and leaves a sharp bottom that concentrates stress.
A gouge is a deeper scratch with displaced material at the edges.

- Low: scratch depth under 5% of skin thickness; blend out with 400-grit and
  restore finish.
- Medium: scratch depth 5%–10% of skin thickness; blend, then re-inspect with
  penetrant; reduces local fatigue life — log for trend monitoring.
- High: scratch depth over 10% of skin thickness or any gouge with material
  displacement; treat as a crack origin and disposition as a dent of equivalent
  depth.

Blend-out limit: total cleaned-up depth may not exceed 10% of nominal skin
thickness, and the blended area must fair smoothly with a 20:1 length-to-depth
ratio. Apply alodine 1200 and two coats of epoxy primer EP-420 after blending.

## 51-30-00 Fastener and Rivet Damage

A missing or smoking rivet (working rivet) indicates load transfer loss and
local fatigue. Missing rivets in a pressure boundary are always at least medium
severity.

### Repair procedure (oversize replacement)

1. Drill out the damaged rivet using the next standard drill size; do not
   elongate the hole.
2. If the hole is oversize beyond 1/64 in, install the next oversize rivet
   NAS1097AD5 (5/32 in) in place of an AD4.
3. Maintain edge distance of 2D minimum and pitch of 4D–6D.
4. For blind locations use CherryMAX CR3213-4 rivets; pull to manufacturer spec.
5. Seal pressure-boundary rivets wet-installed in PR-1440 Class B sealant.

Allowable: no more than three adjacent replaced rivets in one bay without a
doubler. Beyond that, install doubler DBL-2024-T3-040 (PN 51-1042).

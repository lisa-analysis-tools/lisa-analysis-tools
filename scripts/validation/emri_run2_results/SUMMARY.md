# Eight-source Run 2 EMRI waveform comparisons

All eight physical references and all 240 distinct proposals completed on the
frozen CPU array implementation. The default 60-bin half-width, 18-hour-tail
heterodyne accepted 229 proposals. All 115 accepted 1× cases had pinned errors
below 0.1. At 10×, 32 of 114 accepted cases exceeded 0.1 against pinned
harmonics. The largest pinned error was 0.292031 on source 4, `phiK` at 10×.
Here 0.1 is a diagnostic threshold for EMRIs. The full-catalogue MBHB acceptance
requirement pertains to a different source class.

Free harmonic selection changes the comparison. Among 229 accepted proposals,
83 changed the set of free harmonics from the reference. Of those, 52 exceeded
0.1 against the independent free control. A further 14 exceeded 0.1 with the
same harmonic set. The largest free error was 0.773797 on source 3, `qK` at 10×.
All 11 drift refusals reproduced their pinned fallback field-for-field. Three
refusals had free errors above 0.1. The all-exact free control agreed with
independent production dense to within 0.00000415 across all 240 proposals.

Standalone direct sparse exceeded 0.1 against production dense on 209 of 240
proposals. Source 3, random 2 at 10×, reached 2.603232. Across all proposals
the direct kernel used 8,536 track days and 104 exact days. The two worst
references were sources 3 and 6. Widening their direct half-bands from 30 to
120 bins changed the reference errors by less than 0.06%. Both errors repeated
at the tighter cubic tolerance. [Independent sensitivity diagnostics](sensitivity.md)

Each default reference used 35 table days and one exact final day. With zero
tail all 36 days used tables on every source. No reference policy lacked usable
table days. The default half-width produced 123–125 allocated bins per component
(0.001424–0.001447 Hz), and the half-width of 30 produced 63–65 bins. Seven of
eight sources exceeded the 1,048,576-element block target within a single day,
covering 245 of the 280 default table days. The largest one-day geometry
contained 24,157,440 complex values. The largest default table occupied
144,441,360 bytes. The sample cadence, per-policy widths, actual array sizes
and normalized mismatches are also recorded in the JSONL files.

The run used one waveform process at a time on an Apple M2 with 24 GiB. The
32 logged dense and comparison phases totaled 79.1 minutes, excluding time
waiting for the shared lock. Peak process RSS was 5.00 GiB. All eight references
matched their independently called pinned control byte-for-byte, and all 96
selected forward or reverse batch calls matched singleton pixels and labels.
Each system covers the same archived 36-day window before plunge. All catalogue
waveform measurements here are CPU measurements. CUDA FEW/response accuracy,
throughput and VRAM use remain unmeasured by this survey.
[Reproduction, scope and record schema](README.md)

## Per-source and pooled results

| Source | Scale | Accepted / tried | Max accepted error, pinned | Max accepted error, free | Max accepted error, dense | Free mode changes | Direct vs dense, max | Exact free vs dense, max |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 15 / 15 | 0.0131731 | 0.0131731 | 0.0131731 | 0 | 0.265743 | 1.19e-08 |
| 0 | 10 | 15 / 15 | 0.257936 | 0.345975 | 0.345975 | 5 | 0.309127 | 1.29e-08 |
| 1 | 1 | 15 / 15 | 0.0125277 | 0.0125277 | 0.0125277 | 0 | 0.206583 | 6.09e-09 |
| 1 | 10 | 15 / 15 | 0.161065 | 0.231602 | 0.231602 | 4 | 0.278249 | 7.81e-09 |
| 2 | 1 | 15 / 15 | 0.0128397 | 0.175622 | 0.175622 | 9 | 0.155058 | 2.64e-10 |
| 2 | 10 | 15 / 15 | 0.139006 | 0.484048 | 0.484048 | 8 | 0.279792 | 5.23e-10 |
| 3 | 1 | 15 / 15 | 0.0247685 | 0.210986 | 0.210986 | 4 | 1.58623 | 5.79e-09 |
| 3 | 10 | 14 / 15 | 0.231034 | 0.773797 | 0.773797 | 6 | 2.60323 | 9.01e-09 |
| 4 | 1 | 15 / 15 | 0.026497 | 0.117546 | 0.117546 | 4 | 0.339312 | 6.89e-10 |
| 4 | 10 | 15 / 15 | 0.292031 | 0.371763 | 0.371763 | 7 | 0.450553 | 7.71e-10 |
| 5 | 1 | 10 / 15 | 0.0748479 | 0.0919334 | 0.0919334 | 7 | 0.337315 | 3.1e-06 |
| 5 | 10 | 10 / 15 | 0.277198 | 0.290854 | 0.290854 | 8 | 1.1503 | 4.14e-06 |
| 6 | 1 | 15 / 15 | 0.0122219 | 0.15374 | 0.15374 | 7 | 0.397884 | 2.71e-07 |
| 6 | 10 | 15 / 15 | 0.110784 | 0.416933 | 0.416933 | 7 | 0.62937 | 3.77e-07 |
| 7 | 1 | 15 / 15 | 0.00459865 | 0.0470929 | 0.0470929 | 9 | 0.0757974 | 4.46e-08 |
| 7 | 10 | 15 / 15 | 0.0424975 | 0.18884 | 0.18884 | 9 | 0.0969658 | 1.16e-08 |

| Source | Reference direct error | Reference mismatch | Table width (bins) | Zero / table / exact days | Complex values per day | Table bytes | Highest phase RSS (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.260533 | 0.000148 | 123 | 0/35/1 | 829440 | 4959360 | 3.26 |
| 1 | 0.203564 | 0.000128 | 123 | 0/35/1 | 6842880 | 40914720 | 3.62 |
| 2 | 0.14125 | 0.000371 | 123 | 0/35/1 | 6635520 | 39674880 | 4.07 |
| 3 | 1.55796 | 0.015 | 123 | 0/35/1 | 4147200 | 24796800 | 3.63 |
| 4 | 0.328366 | 0.000427 | 123 | 0/35/1 | 6946560 | 41534640 | 5.00 |
| 5 | 0.293052 | 0.00208 | 123 | 0/35/1 | 24157440 | 144441360 | 4.23 |
| 6 | 0.390048 | 0.000906 | 125 | 0/35/1 | 21358080 | 129780000 | 4.65 |
| 7 | 0.0742655 | 2.1e-05 | 125 | 0/35/1 | 21980160 | 133560000 | 4.45 |

| Scale | Comparison | Cases | Errors above 0.1 | Error range | Max normalized mismatch |
|---:|---|---:|---:|---:|---:|
| 1 | Accepted vs pinned | 115 | 0 | 0.00018897–0.074848 | 0.00013597 |
| 1 | Accepted vs free | 115 | 12 | 0.00018897–0.21099 | 0.00063687 |
| 1 | Guard fallback vs free | 5 | 0 | 0.027248–0.052204 | 6.5451e-05 |
| 1 | Direct vs dense | 120 | 105 | 0.07032–1.5862 | 0.01512 |
| 1 | Exact free vs dense | 120 | 0 | 1.8866e-10–3.0965e-06 | 2.3772e-13 |
| 10 | Accepted vs pinned | 114 | 32 | 0.0018271–0.29203 | 0.001728 |
| 10 | Accepted vs free | 114 | 54 | 0.0018271–0.7738 | 0.0081787 |
| 10 | Guard fallback vs free | 6 | 3 | 0.060072–0.24491 | 0.00077792 |
| 10 | Direct vs dense | 120 | 104 | 0.047572–2.6032 | 0.018365 |
| 10 | Exact free vs dense | 120 | 0 | 8.8415e-11–4.1449e-06 | 2.6702e-13 |

| Nominal scale | Pinned displacement range | Free displacement range | Dense displacement range |
|---:|---:|---:|---:|
| 1 | 0.12224–1.1241 | 0.12224–1.1243 | 0.12224–1.1243 |
| 10 | 0.49452–16.037 | 0.49452–16.037 | 0.49452–16.037 |

| Non-reference singleton | Calls | Min / median / max (s) |
|---|---:|---:|
| Independent dense | 240 | 2.12 / 3.09 / 6.29 |
| All-exact pinned | 240 | 2.14 / 2.69 / 5.12 |
| All-exact free | 240 | 2.16 / 2.7 / 5.06 |
| Direct sparse | 240 | 0.0667 / 0.362 / 1.59 |
| Accepted heterodyne | 229 | 0.0727 / 0.14 / 0.448 |
| Guard fallback | 11 | 2.27 / 3.98 / 4.6 |

| Policy | Pilot accepted / scored | Max accepted pinned error | Max accepted free error |
|---|---:|---:|---:|
| side60_tail64800 | 14 / 16 | 0.108519 | 0.446526 |
| side30_tail64800 | 14 / 16 | 0.108699 | 0.446556 |
| side60_tail0 | 14 / 16 | 0.10852 | 0.446526 |

229/240 proposals accepted on the default policy, 32 accepted pinned errors and 66 accepted free errors above 0.1. 0 unsupported reference setups. 96 reordered or forward batch calls checked.

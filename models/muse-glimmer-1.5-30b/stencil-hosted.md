# Muse Glimmer 1.5 30B: Stencil (hosted)

- Openbot (`stencil-long`, undisclosed weight precision and hardware): 61/100 score, 27m 40s (1,660.0 s), 40.8 wall tokens/s (includes relay and network time), 67,654 output tokens, 1 summary (62.79 s).
- Passed 30/30 closed-phone tests and local desktop round trip.
- Blocking defect: after hiding an agent, owners and admins lost management access and got HTTP 404 on edits until restore by known ID. Local Glimmer kept management access working.

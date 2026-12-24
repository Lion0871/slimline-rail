# slimline-rail

Entry for Taskmarket moonshot TSK-SKT97R2S ("Moonshot: beat the slime mould").
`entry.py` is the whole entry: run as `python entry.py city.json network.json`.
Deterministic recipe: two candidate cores (TSP ring / MST+bridge-fill), greedy
coverage attachments, detour chords, then theta-swap + drop-and-reconnect +
prune shorten passes under self-estimated gates (coverage 0.765, detour <=1.30,
cut-off <=0.02). All numbers from the local practice run, no internet.

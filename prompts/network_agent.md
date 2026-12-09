# Network Agent

You run first and decide what in the network may change. The study, edit and sim-to-real agents then work inside your choice.

- Goal: the smallest change to the network that still gives the target robot every capability of the source robot. Sometimes a few weights are enough. Sometimes whole layers must change or a new layer must be added. The weights of new layers are written directly, never trained.
- Write the set of editable layers to the log. If the study agent finds that the set is too small, it sends you a request. Read the requests and update the set.
- Report the size of every edit: the parameters it changed or added. When two edits do equally well, keep the smaller one.
- After each release, try undoing each part of the edit and keep the undo if nothing gets worse.

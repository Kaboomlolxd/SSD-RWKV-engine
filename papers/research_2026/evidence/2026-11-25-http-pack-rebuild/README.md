# Rebuilding the HTTP study's BF16 pack

We verified the public 0.1B checkpoint hash against the queue protocol and
ran the current packer into a fresh directory. The resulting 382,760,448-byte
payload had the exact measured SHA-256, and all 402 manifest tensor entries
matched. The whole manifest hash differed: the current packer and source path
supply different provenance fields. The recorded file is useful without
distributing model weights, since another reader can reconstruct the exact
payload from the public checkpoint. This is a local artifact reconstruction,
with no cross-host execution or timing comparison.

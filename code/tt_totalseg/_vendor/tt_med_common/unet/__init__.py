"""The plans-driven nnU-Net engine on TTNN, shared by totalsegmentator-p150 and nnunet-resenc-p150 (FleXray uses its
conv3d blocking and `ops.Conv`): `arch` (the architecture block contract), `network.TtUNet`, `ops`, `blocking`,
`profiles`, `trace` (one live tile trace per process), `tile_io` (channel padding and layout on the device),
`layout` (ttnn-free host conversions) and `compare` (metrics). A port subclasses `network.TtUNet` to name its
environment switches."""

I collect the results of some failed attempts at alternative network architectures here.

The baseline is a 128x10 SE network with AZ-style policy head and WDL value head, trained for 200k steps on the CCRL dataset with the standard learning rate schedule and {policy,value}_weight = 1.
For many of these, I may decide to stop them early when it is obvious that they will be worse (early results are usually a good indicator for final results).


- GCNet: Non-local Networks Meet Squeeze-Excitation Networks and Beyond https://arxiv.org/abs/1904.11492 https://github.com/Cyanogenoid/lczero-training/tree/gcnet

The end result was basically the same (0.002 better policy loss, equal value loss). With the speed hit this incurs, this is not worth it.

- Compact Generalized Non-local Network https://arxiv.org/abs/1810.13125 https://github.com/Cyanogenoid/lczero-training/tree/cgnl 

This was significantly worse at 50k steps, so I stopped it.

- Non-local Neural Networks https://arxiv.org/abs/1711.07971 https://github.com/Cyanogenoid/lczero-training/tree/nl

This was basically equal to the baseline, presumably because its impact is hidden by a residual connection. Thus, not worth it since it only adds complexity for no gain.

- Deformable ConvNets v2: More Deformable, Better Results https://arxiv.org/abs/1811.11168 https://github.com/Cyanogenoid/lczero-training/tree/dcn

More deformable, more slow, worse results at 50k steps.

- Instance Norm https://github.com/Cyanogenoid/lczero-training/tree/instance-norm

It would be nice if we could get rid of Batch Renormalisation, which requires continuous manual tweaking throughout an RL training run. This is not the solution.

- Layer Norm https://github.com/Cyanogenoid/lczero-training/tree/layer-norm

This isn't it either.

- Upsample to 16x16.

Using nearest neighbours. This is a sanity to confirm that using the native board size is better.

- Inception block https://arxiv.org/abs/1602.07261 https://github.com/Cyanogenoid/lczero-training/tree/inception

This uses the Inception-ResNet-v2-C block, which in the paper is applied on 8x8 feature maps, i.e. same size as for us.

- Spatially separable convolutions https://github.com/Cyanogenoid/lczero-training/tree/spatial-separable

The inception block above basically decomposes a 3x3 convolution into a 3x1 and a 1x3 convolution to same computation, allowing more filters to be used. Using just this idea of spatial separable convs, results are worse than normal convs.

- Expand filters when going deeper into the network. https://github.com/Cyanogenoid/lczero-training/tree/expand

A network with [48, 48, 48, 96, 96, 96, 96, 192, 192, 192] was worse than the 128x10. 48 is probably too small, so the idea might still work when using more filters.
A network with [64, 64, 64, 128, 128, 128, 128, 256, 256, 26] was better than the 128x10, but is slower.

- Inverted bottleneck https://github.com/Cyanogenoid/lczero-training/tree/inverted-bottleneck

Inspired by MobileNet V2, an inverted bottleneck has higher channel counts in the residual block branch than in the skip branch. 128 conv -> 128 conv is replaced with 256 conv -> 64 conv, with 64 channels in the skip branch, which requires about the same amount of computation.
Seems to be worse though.

- Expanding filter size throughout network
Tried mf = {192, 256, 384}. 3 blocks of mf/4, 4 blocks of mf/2, 3 blocks of mf filters.

- Scale skip branch with sigmoided features from residual block branch.

- Group Norm, 8 groups
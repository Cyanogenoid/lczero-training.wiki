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
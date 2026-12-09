"""Original raw-image augmentation with reproducible sample-ordinal randomness."""
import copy
import sys

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

# Keep the training environment's already imported NumPy/Pillow/Torch versions.
# Optional augmentation dependencies live outside the shared runtime environment.
sys.path.insert(0,'/data/s2/minseok/rdt2-assets/python-extras/image-augmentation')
from data.image_corrupt import seq,SplitHalfAffineAugmenter


class ImageAugmentation:
    def __init__(self,seed=20261105):
        assert isinstance(seed,int) and seed>=0
        self.seed=seed

    def __call__(self,image,ordinal):
        assert isinstance(ordinal,int) and ordinal>=0 and image.mode=='RGB'
        seed=(self.seed+ordinal)%(2**31)
        sequence=copy.deepcopy(seq);sequence.seed_(seed)
        for augmenter in sequence.get_all_children(flat=True):
            if isinstance(augmenter,SplitHalfAffineAugmenter):
                # The upstream custom affine is absent from get_children_lists.
                # Both halves intentionally share this one advancing RNG.
                assert augmenter.affine_left is augmenter.affine_right
                augmenter.affine_left.seed_((seed+1)%(2**31))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            image=transforms.ColorJitter(brightness=0.3,contrast=0.4,saturation=0.5,hue=0.03)(image)
        return Image.fromarray(sequence(images=np.array(image)[None])[0])

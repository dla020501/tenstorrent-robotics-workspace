"""Avoid tile padding blow-up in large emitted broadcast intermediates.

    Keep only exceptionally large repeats row-major until the following emitted
    reshape removes singleton axes. Shapes and values are unchanged on device.
"""
import math


class LargeRepeatTTNN:
    def __init__(self,original):
        self.original=original;self.large_repeat_calls=0

    def __getattr__(self,name):return getattr(self.original,name)

    def repeat(self,value,repeats,**kwargs):
        shape=[int(a)*int(b) for a,b in zip(value.shape,repeats)]
        padded=list(shape)
        if len(padded)>=2:
            padded[-2]=(padded[-2]+31)//32*32;padded[-1]=(padded[-1]+31)//32*32
        if len(shape)>=4 and math.prod(padded)*4>1024**3:
            value=self.original.to_layout(value,self.original.ROW_MAJOR_LAYOUT)
            self.large_repeat_calls+=1
        return self.original.repeat(value,repeats,**kwargs)


def install(module):
    if not isinstance(module.ttnn,LargeRepeatTTNN):module.ttnn=LargeRepeatTTNN(module.ttnn)
    return module.ttnn
